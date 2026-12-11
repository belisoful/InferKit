#!/usr/bin/env python3
"""Generate the Pixtral 12B tool-prompt reference: what `mistral_common` encodes for a tool request.

Pixtral 12B ships a chat template that renders no tools; its tools are encoded by `mistral_common`'s v3
instruct tokenizer from the release's `tekken.json` (mistralai/Pixtral-12B-2409). `NFKMLXToolCalling.mistralV3ToolTemplate`
renders the same requests, and `NFKMLXMistralToolPromptTests` holds it to this output: the text, and, for
the cases without a picture, the token ids, which the release's `tokenizer.json` must reproduce from that text.
A picture's tokens (`[IMG]`, `[IMG_BREAK]`, `[IMG_END]`) are recorded as one `[IMG]`, the marker the template
writes and the vision prompt expands.

Each case is a request in the shape a caller sends it: tools as name, description, and parameters, and
calls under the ids the backend writes (`call_` and hexadecimal digits). The ids `mistral_common` reads are
nine letters and digits, so each is given as the last nine letters and digits of the caller's id, the map
`NFKMLXToolCalling.mistralCallIdentifier` applies. A v3 assistant turn holds text or calls, never both.

Run in a virtual environment with `mistral_common[opencv]` and Pillow installed, on a directory holding the
release's `tekken.json`:
    python3 -I Tools/reference-parity/generate_mistral_v3_tool_prompts.py <directory> [output.json]
"""
import json
import re
import sys

from PIL import Image

from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

TOOLS = [
    {"name": "get_weather", "description": "Current weather in a city.",
     "parameters": {"type": "object",
                    "properties": {"city": {"type": "string", "description": "The city name."},
                                   "unit": {"type": "string", "description": "celsius or fahrenheit.",
                                            "enum": ["celsius", "fahrenheit"]}},
                    "required": ["city"]}},
    {"name": "speak", "description": "Speaks text aloud.",
     "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}},
]
WEATHER_ID = "call_4be1f07a9c3d52e8"
SPEAK_ID = "call_0d9e7b6a5c4f3e21"
PICTURE = "picture"


def mistral_id(identifier):
    tail = re.sub(r"[^A-Za-z0-9]", "", identifier)[-9:]
    return tail.rjust(9, "0")


def call(identifier, name, arguments):
    return {"id": identifier, "name": name, "argumentsJSON": json.dumps(arguments)}


CASES = {
    "declared": (TOOLS, [{"role": "user", "content": "What is the weather in Paris?"}]),
    "after_a_chat": (TOOLS, [
        {"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello.  "}, {"role": "user", "content": "Weather in Paris?"},
        {"role": "user", "content": "In celsius."}]),
    "tool_conversation": (TOOLS, [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is the weather in Paris, and say it aloud?"},
        {"role": "assistant", "content": "", "tool_calls": [
            call(WEATHER_ID, "get_weather", {"unit": "celsius", "city": "Paris"}),
            call(SPEAK_ID, "speak", {"prompt": "It is 18 degrees."})]},
        {"role": "tool", "tool_call_id": WEATHER_ID, "content": "18 C and clear"},
        {"role": "tool", "tool_call_id": SPEAK_ID, "content": "{\"spoken\": true, \"seconds\": 2}"},
    ]),
    "after_an_answer": (TOOLS, [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "", "tool_calls": [call(WEATHER_ID, "get_weather", {"city": "Paris"})]},
        {"role": "tool", "tool_call_id": WEATHER_ID, "content": "18 C"},
        {"role": "assistant", "content": "It is 18 C in Paris."},
        {"role": "user", "content": "Thanks."},
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "And Rome?"},
    ]),
    "opens_on_the_assistant": (TOOLS, [
        {"role": "assistant", "content": "Welcome."},
        {"role": "user", "content": "Weather in Paris?"},
    ]),
    "picture": (TOOLS, [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": [{"type": "image"},
                                     {"type": "text", "text": "Is it sunny here, and in Paris?"}]},
    ]),
    "without_tools": (None, [
        {"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "How are you?"}]),
}


def mistral_content(content):
    if isinstance(content, str):
        return content
    chunks = []
    for part in content:
        if part["type"] == "image":
            chunks.append(ImageChunk(image=Image.new("RGB", (32, 32), (200, 120, 40))))
        else:
            chunks.append(TextChunk(text=part["text"]))
    return chunks


def mistral_message(message):
    role = message["role"]
    if role == "system":
        return SystemMessage(content=message["content"])
    if role == "user":
        return UserMessage(content=mistral_content(message["content"]))
    if role == "tool":
        return ToolMessage(content=message["content"], tool_call_id=mistral_id(message["tool_call_id"]))
    calls = [ToolCall(id=mistral_id(c["id"]), function=FunctionCall(name=c["name"], arguments=c["argumentsJSON"]))
             for c in message.get("tool_calls", [])]
    return AssistantMessage(content=message["content"] or None, tool_calls=calls or None)


def main():
    directory = sys.argv[1]
    tokenizer = MistralTokenizer.from_file(directory + "/tekken.json")
    record = {"tools": TOOLS, "cases": {}}
    for name, (declared, messages) in CASES.items():
        tools = [Tool(function=Function(**tool)) for tool in declared] if declared else None
        encoded = tokenizer.encode_chat_completion(
            ChatCompletionRequest(tools=tools, messages=[mistral_message(m) for m in messages]))
        text = re.sub(r"\[IMG\](?:\[IMG\]|\[IMG_BREAK\])*\[IMG_END\]", "[IMG]", encoded.text)
        case = {"tools": declared is not None, "messages": messages, "text": text}
        if text == encoded.text:
            case["tokens"] = encoded.tokens
        record["cases"][name] = case
    text = json.dumps(record, ensure_ascii=False, indent=1)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as handle:
            handle.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
