#!/usr/bin/env python3
"""Generate the Mistral Small 3 tool-prompt reference: what `mistral_common` encodes for a tool request.

Mistral Small 3 (2501) ships a chat template that renders no tools; its tools are encoded by
`mistral_common`'s v7 instruct tokenizer from the release's `tekken.json`. `NFKMLXToolCalling.mistralToolTemplate`
renders the same requests, and `NFKMLXMistralToolPromptTests` holds it to this output: the text, and the
token ids, which the release's `tokenizer.json` must reproduce from that text.

Each case is a request in the shape a caller sends it: tools as name, description, and parameters, and
calls under the ids the backend writes (`call_` and hexadecimal digits). The ids `mistral_common` reads are
nine letters and digits, so each is given as the last nine letters and digits of the caller's id, the map
`NFKMLXToolCalling.mistralCallIdentifier` applies.

Run in a virtual environment with `mistral_common` installed:
    python3 -I Tools/reference-parity/generate_mistral_tool_prompts.py <release directory> [output.json]
"""
import json
import re
import sys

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


def mistral_id(identifier):
    tail = re.sub(r"[^A-Za-z0-9]", "", identifier)[-9:]
    return tail.rjust(9, "0")


def call(identifier, name, arguments):
    return {"id": identifier, "name": name, "argumentsJSON": json.dumps(arguments)}


CASES = {
    "declared": [{"role": "user", "content": "What is the weather in Paris?"}],
    "after_a_chat": [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Hi"},
                     {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Weather in Paris?"},
                     {"role": "user", "content": "In celsius."}],
    "tool_conversation": [
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "What is the weather in Paris, and say it aloud?"},
        {"role": "assistant", "content": "", "tool_calls": [
            call(WEATHER_ID, "get_weather", {"unit": "celsius", "city": "Paris"}),
            call(SPEAK_ID, "speak", {"prompt": "It is 18 degrees."})]},
        {"role": "tool", "tool_call_id": WEATHER_ID, "content": "18 C and clear"},
        {"role": "tool", "tool_call_id": SPEAK_ID, "content": "spoken"},
    ],
    "after_an_answer": [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": "Checking.", "tool_calls": [call(WEATHER_ID, "get_weather", {"city": "Paris"})]},
        {"role": "tool", "tool_call_id": WEATHER_ID, "content": "18 C"},
        {"role": "assistant", "content": "It is 18 C in Paris."},
        {"role": "user", "content": "And Rome?"},
    ],
}


def mistral_message(message):
    role = message["role"]
    if role == "system":
        return SystemMessage(content=message["content"])
    if role == "user":
        return UserMessage(content=message["content"])
    if role == "tool":
        return ToolMessage(content=message["content"], tool_call_id=mistral_id(message["tool_call_id"]))
    calls = [ToolCall(id=mistral_id(c["id"]), function=FunctionCall(name=c["name"], arguments=c["argumentsJSON"]))
             for c in message.get("tool_calls", [])]
    return AssistantMessage(content=message["content"] or None, tool_calls=calls or None)


def main():
    directory = sys.argv[1]
    tokenizer = MistralTokenizer.from_file(directory + "/tekken.json")
    tools = [Tool(function=Function(**tool)) for tool in TOOLS]
    record = {"tools": TOOLS, "cases": {}}
    for name, messages in CASES.items():
        encoded = tokenizer.encode_chat_completion(
            ChatCompletionRequest(tools=tools, messages=[mistral_message(m) for m in messages]))
        record["cases"][name] = {"messages": messages, "text": encoded.text, "tokens": encoded.tokens}
    text = json.dumps(record, ensure_ascii=False, indent=1)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as handle:
            handle.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
