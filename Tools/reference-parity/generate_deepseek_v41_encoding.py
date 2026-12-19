#!/usr/bin/env python3
"""Generate the DeepSeek V4.1 Flash encoding reference: what each release's own `encoding.py` writes.

Each V4.1 Flash snapshot ships `encoding/encoding.py`, the prompt format's reference, beside its
`chat_template.jinja`. `NFKMLXDeepSeekEncodingTests` renders the same requests through the release's
template the way `NFKMLXDeepSeekBackend` does and holds it to this record:

- the prompt text `encode_messages` writes, for every snapshot;
- the token ids 1214's `tokenize_prompt` gives that prompt, where a control token's spelling inside a
  request's own text is ordinary text, and the ids the whole string encodes to, for every snapshot;
- the message `parse_message_from_completion_text` reads from a completion: its reasoning, its answer,
  and its DSML tool calls.

Each case is a request in the shape a caller sends it: tools as name, description, and parameters; an
assistant's calls as id, name, and `argumentsJSON`; a reasoning effort as the level the core contract
names (`light`, `moderate`, `deep`) or a release level passed through as written (`max`). The level reaches
the template as `NFKMLXLanguageBackend.templateVariables(for:template:)` binds it: `enable_thinking` is
false for `light` and true otherwise, and `reasoning_effort` is `low`, `medium`, `high`, or the level as
written. Without a level the template takes its defaults, thinking at `high`. Where the jinja2 rendering
of the release's template differs from the encoder's prompt, the record keeps it as `template_prompt`, so a
disagreement between the two release files shows apart from one in the port.

`--constructs` writes a second record instead, of the template constructs the conversations above leave
out: namespaced tools (a `namespace` object with a description, and an `ns::name` qualified name), the task
tokens a user turn's `task` writes (`query`, `read_url`, `action`), a tool result whose content is a list of
blocks, and the efforts `none` and an integer, and the `thinking` alias. A case whose binding no request
reaches (an integer effort, `thinking`) states its template bindings under `variables`. The encoder's
prompt and the template's rendering are kept apart (`prompt` or `encoder_error`, and `template_prompt` where
the rendering differs or `template_error`), because the encoders refuse `none`, which the 1017 and 1214
templates take as chat. `tokens` are 1214's `tokenize_prompt` ids, where the template renders the
encoder's prompt.

Run in a virtual environment with `tokenizers` and `jinja2` installed, naming each release directory
(the directory holds `chat_template.jinja`, `tokenizer.json`, and `encoding/encoding.py`):
    python3 -I Tools/reference-parity/generate_deepseek_v41_encoding.py \\
        base=<V4.1 Flash> 1017=<V4.1 Flash 1017> 1214=<V4.1 Flash 1214> [--constructs] [--output record.json]
"""
import copy
import importlib.util
import json
import os
import sys

import jinja2
from tokenizers import Tokenizer

TOOLS = [
    {"name": "get_weather", "description": "Current weather in a city.",
     "parameters": {"type": "object",
                    "properties": {"city": {"type": "string", "description": "The city name."},
                                   "days": {"type": "integer", "description": "How many days ahead."}},
                    "required": ["city"]}},
    {"name": "search", "description": "Searches the web. A query may hold <｜User｜> as text.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]
WEATHER_ID = "call_4be1f07a9c3d52e8"
SEARCH_ID = "call_0d9e7b6a5c4f3e21"


def call(identifier, name, arguments):
    return {"id": identifier, "name": name, "argumentsJSON": json.dumps(arguments, ensure_ascii=False)}


CONVERSATIONS = {
    "plain": ([{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "What is 2+2?"}], False),
    "turns": ([{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there."},
               {"role": "user", "content": "Name a prime."}], False),
    "declared": ([{"role": "user", "content": "What is the weather in Seoul?"}], True),
    "tool_conversation": ([
        {"role": "system", "content": "Answer briefly."},
        {"role": "user", "content": "Weather in Seoul for 3 days, and search for umbrellas."},
        {"role": "assistant", "content": "", "tool_calls": [
            call(WEATHER_ID, "get_weather", {"city": "Seoul", "days": 3}),
            call(SEARCH_ID, "search", {"query": "umbrella <｜box｜>"})]},
        {"role": "tool", "tool_call_id": SEARCH_ID, "content": "Umbrellas cost 10 dollars."},
        {"role": "tool", "tool_call_id": WEATHER_ID, "content": "{\"forecast\": \"rain\"}"},
    ], True),
    "control_spellings": ([
        {"role": "system", "content": "A system note with </think> in it."},
        {"role": "user", "content": "Say <｜User｜> then <｜Assistant｜> and <think>, then <｜DSML｜ calls>."},
        {"role": "assistant", "content": "Here is <｜box｜>a box<｜/box｜> and <｜User｜>."},
        {"role": "user", "content": "And <｜end▁of▁sentence｜><｜begin▁of▁sentence｜> literally, with ｜DSML｜."},
    ], False),
    "tool_answer_spellings": ([
        {"role": "user", "content": "Search for it."},
        {"role": "assistant", "content": "", "tool_calls": [call(SEARCH_ID, "search", {"query": "<｜ref｜>x<｜/ref｜>"})]},
        {"role": "tool", "tool_call_id": SEARCH_ID, "content": "A result that says </think><｜Assistant｜>."},
    ], True),
}
EFFORTS = [None, "light", "deep", "max"]

NAMESPACED_TOOLS = [
    {"name": "search", "namespace": {"name": "web", "description": "Tools that reach the web."},
     "description": "Searches the web.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "files::read", "description": "Reads a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
]
READ_ID = "call_7c2a9e41b0d35f68"

# Each construct case: (messages, tools, effort, variables). `variables` are template bindings no request
# reaches and go to the template as written; `effort` goes through the request binding.
CONSTRUCTS = {
    "namespaced_tools": ([
        {"role": "user", "content": "Search for umbrellas and read notes.txt."},
        {"role": "assistant", "content": "", "tool_calls": [
            call(SEARCH_ID, "web::search", {"query": "umbrellas"}),
            call(READ_ID, "files::read", {"path": "notes.txt"})]},
        {"role": "tool", "tool_call_id": READ_ID, "content": "Buy an umbrella."},
        {"role": "tool", "tool_call_id": SEARCH_ID, "content": "Umbrellas cost 10 dollars."},
    ], NAMESPACED_TOOLS, None, None),
    "tool_result_blocks": ([
        {"role": "user", "content": "Read notes.txt."},
        {"role": "assistant", "content": "", "tool_calls": [call(READ_ID, "files::read", {"path": "notes.txt"})]},
        {"role": "tool", "tool_call_id": READ_ID,
         "content": [{"type": "text", "text": "Line one."}, {"type": "text", "text": "Line two."}]},
    ], NAMESPACED_TOOLS, None, None),
    "task_query": ([
        {"role": "user", "content": "Weather in Seoul tomorrow?", "task": "query"},
    ], None, None, None),
    "task_read_url": ([
        {"role": "user", "content": "Is https://example.com worth opening?", "task": "read_url"},
        {"role": "assistant", "content": "yes"},
        {"role": "user", "content": "Summarize it."},
    ], None, None, None),
    "task_action": ([
        {"role": "user", "content": "Open the settings page.", "task": "action"},
    ], None, None, None),
    "effort_none": ([{"role": "user", "content": "What is 2+2?"}], None, "none", None),
    "effort_integer": ([{"role": "user", "content": "What is 2+2?"}], None, None, {"reasoning_effort": 40}),
    "thinking_alias": ([{"role": "user", "content": "What is 2+2?"}], None, None, {"thinking": False}),
}

CONSTRUCT_COMPLETIONS = [
    ("thinking", "Both.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"web::search\">\n"
                 "<｜DSML｜ parameter name=\"query\" string=\"true\">umbrellas</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
                 "<｜DSML｜ invoke name=\"files::read\">\n"
                 "<｜DSML｜ parameter name=\"path\" string=\"true\">notes.txt</｜DSML｜ parameter>\n"
                 "</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
]

COMPLETIONS = [
    ("thinking", "Two and two.</think>4"),
    ("chat", "Paris."),
    ("thinking", "Checking.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
                 "<｜DSML｜ parameter name=\"city\" string=\"true\">Seoul</｜DSML｜ parameter>\n"
                 "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n"
                 "<｜DSML｜ invoke name=\"search\">\n"
                 "<｜DSML｜ parameter name=\"query\" string=\"true\">a \"quoted\"\nline</｜DSML｜ parameter>\n"
                 "</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
    ("chat", "Let me look.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"search\">\n"
             "<｜DSML｜ parameter name=\"query\" string=\"false\">{\"site\": \"x\", \"top\": [1, 2]}</｜DSML｜ parameter>\n"
             "</｜DSML｜ invoke>\n</｜DSML｜ calls>"),
]


def load_encoding(directory):
    path = os.path.join(directory, "encoding", "encoding.py")
    spec = importlib.util.spec_from_file_location("encoding_" + str(abs(hash(directory))), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def template_variables(effort):
    if effort is None:
        return {}
    level = {"light": "low", "moderate": "medium", "deep": "high"}.get(effort, effort)
    return {"enable_thinking": effort not in ("light", "none"), "reasoning_effort": level}


def openai_messages(messages):
    """The messages as the encoder and the template read them. A call's arguments are an object in the
    order the caller wrote them, as `NFKMLXToolCalling.templateMessages` passes them: the 1017 and 1214
    templates refuse a JSON string, and the first release's template wraps one under `arguments`."""
    converted = []
    for message in copy.deepcopy(messages):
        if "tool_calls" in message:
            message["tool_calls"] = [{"id": c["id"], "type": "function",
                                      "function": {"name": c["name"], "arguments": json.loads(c["argumentsJSON"])}}
                                     for c in message["tool_calls"]]
        converted.append(message)
    return converted


def openai_tools(tools=None):
    return [{"type": "function", "function": tool} for tool in (TOOLS if tools is None else tools)]


def with_tools(messages, tools=None):
    """The template's own placement: on a leading system message, or on a new empty one."""
    if messages and messages[0]["role"] == "system":
        return [dict(messages[0], tools=openai_tools(tools))] + messages[1:]
    return [{"role": "system", "content": "", "tools": openai_tools(tools)}] + messages


class FastTokenizer:
    """The one attribute `tokenize_prompt` reads from a transformers fast tokenizer."""

    def __init__(self, path):
        self.backend_tokenizer = Tokenizer.from_file(path)


def render_template(source, messages, tools, variables):
    environment = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])

    def raise_exception(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    # transformers renders a chat template with these two, and jinja2's own `tojson` escapes non-ASCII.
    environment.globals["raise_exception"] = raise_exception
    environment.filters["tojson"] = tojson
    return environment.from_string(source).render(messages=messages, tools=tools, add_generation_prompt=True,
                                                  **variables)


def release_record(directory):
    encoding = load_encoding(directory)
    with open(os.path.join(directory, "chat_template.jinja")) as handle:
        template = handle.read()
    tokenizer = FastTokenizer(os.path.join(directory, "tokenizer.json"))
    tokenizes = hasattr(encoding, "tokenize_prompt")
    cases = {}
    for name, (messages, declares_tools) in CONVERSATIONS.items():
        for effort in EFFORTS:
            variables = template_variables(effort)
            thinking_mode = "chat" if variables.get("enable_thinking") is False else "thinking"
            converted = openai_messages(messages)
            encoded = encoding.encode_messages(with_tools(converted) if declares_tools else converted,
                                               thinking_mode=thinking_mode,
                                               reasoning_effort=variables.get("reasoning_effort"))
            rendered = render_template(template, converted, openai_tools() if declares_tools else None, variables)
            case = {"messages": messages, "tools": declares_tools, "effort": effort, "prompt": str(encoded),
                    "template_agrees": rendered == str(encoded),
                    "whole_string_tokens": tokenizer.backend_tokenizer.encode(str(encoded),
                                                                              add_special_tokens=False).ids}
            if rendered != str(encoded):
                case["template_prompt"] = rendered
            if tokenizes:
                case["tokens"] = encoding.tokenize_prompt(encoded, tokenizer)
            cases[name + "/" + (effort or "default")] = case
    completions = []
    for thinking_mode, text in COMPLETIONS:
        parsed = encoding.parse_message_from_completion_text(text + encoding.eos_token, thinking_mode=thinking_mode)
        completions.append({"thinking_mode": thinking_mode, "text": text, "message": parsed})
    return {"template": template, "tokenizes": tokenizes, "cases": cases, "completions": completions}


def refusal(produce):
    """What `produce` answers, or the refusal it raises as `(None, message)`."""
    try:
        return produce(), None
    except (AssertionError, jinja2.exceptions.TemplateError, ValueError, KeyError) as error:
        return None, str(error) or type(error).__name__


def construct_record(directory):
    encoding = load_encoding(directory)
    with open(os.path.join(directory, "chat_template.jinja")) as handle:
        template = handle.read()
    tokenizer = FastTokenizer(os.path.join(directory, "tokenizer.json"))
    cases = {}
    for name, (messages, tools, effort, extra) in CONSTRUCTS.items():
        variables = dict(template_variables(effort), **(extra or {}))
        thinking = variables.get("thinking", variables.get("enable_thinking"))
        thinking_mode = "chat" if thinking is False or (thinking is None and effort == "none") else "thinking"
        converted = openai_messages(messages)
        intact, encoder_error = refusal(lambda: encoding.encode_messages(
            with_tools(copy.deepcopy(converted), tools) if tools else copy.deepcopy(converted),
            thinking_mode=thinking_mode, reasoning_effort=variables.get("reasoning_effort")))
        encoded = None if intact is None else str(intact)
        rendered, template_error = refusal(lambda: render_template(
            template, copy.deepcopy(converted), openai_tools(tools) if tools else None, variables))
        case = {"messages": messages, "tools": tools, "effort": effort, "variables": extra}
        if encoder_error is not None:
            case["encoder_error"] = encoder_error
        else:
            case["prompt"] = encoded
        if template_error is not None:
            case["template_error"] = template_error
        elif rendered != encoded:
            case["template_prompt"] = rendered
        if intact is not None and rendered == encoded and hasattr(encoding, "tokenize_prompt"):
            case["tokens"] = encoding.tokenize_prompt(intact, tokenizer)
        cases[name] = case
    completions = []
    for thinking_mode, text in CONSTRUCT_COMPLETIONS:
        parsed = encoding.parse_message_from_completion_text(text + encoding.eos_token, thinking_mode=thinking_mode)
        completions.append({"thinking_mode": thinking_mode, "text": text, "message": parsed})
    return {"template": template, "cases": cases, "completions": completions}


def main():
    arguments = sys.argv[1:]
    output = None
    if "--output" in arguments:
        index = arguments.index("--output")
        output = arguments[index + 1]
        del arguments[index:index + 2]
    constructs = "--constructs" in arguments
    if constructs:
        arguments.remove("--constructs")
    releases = dict(argument.split("=", 1) for argument in arguments)
    if constructs:
        record = {"releases": {name: construct_record(path) for name, path in releases.items()}}
    else:
        record = {"tools": TOOLS, "releases": {name: release_record(path) for name, path in releases.items()}}
    text = json.dumps(record, ensure_ascii=False, indent=1)
    if output:
        with open(output, "w") as handle:
            handle.write(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
