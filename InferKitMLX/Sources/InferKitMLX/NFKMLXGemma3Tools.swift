//
//  NFKMLXGemma3Tools.swift
//  InferKitMLX
//
//  Tool calling on Gemma 3. Google publishes no tool syntax for Gemma 3 and its chat template renders no
//  tools, so a request that offers tools renders through InferKit's own template: Gemma's turns, the
//  declarations in the first user turn, a call written as a Python list, and the results returned in a
//  user turn. A release whose own template renders tools (FunctionGemma) renders through that one.
//
//  Introduced in InferKit 0.4.0.
//

import Foundation

extension NFKMLXGemma3Model {

    /// InferKit's Gemma 3 tool template, read with ``NFKMLXToolCallFormat/pythonic``.
    ///
    /// @discussion Gemma 3 has two roles, so the template follows the release's own: a system message opens the
    /// first user turn, and an assistant turn is a `model` turn. The declarations follow it as one JSON object
    /// per line, after an instruction to reply with only a Python list of calls when calling. A past call is
    /// written back as that list, each argument a JSON literal, which the reader takes as a Python one. A run of
    /// tool results becomes one user turn, a line per result naming its tool.
    static let toolTemplate = #"""
        {{- bos_token -}}
        {%- if messages and messages[0].role == 'system' -%}
            {%- set preamble = (messages[0].content | trim) + '\n\n' -%}
            {%- set conversation = messages[1:] -%}
        {%- else -%}
            {%- set preamble = '' -%}
            {%- set conversation = messages -%}
        {%- endif -%}
        {%- if tools -%}
            {%- set declared = namespace(text='') -%}
            {%- for tool in tools -%}
                {%- set declared.text = declared.text + ((tool.function or tool) | tojson) + '\n' -%}
            {%- endfor -%}
            {%- set preamble = preamble + 'You can call the functions declared below. To call one or more of them, reply with only a Python list of calls, such as [function_name(argument="value"), other_function(count=2)], and write nothing else in that reply. When no call is needed, answer normally.\n\nFunctions:\n' + declared.text + '\n' -%}
        {%- endif -%}
        {%- set state = namespace(opened=false) -%}
        {%- for message in conversation -%}
            {%- if message.role == 'tool' -%}
                {%- if loop.first or conversation[loop.index0 - 1].role != 'tool' -%}
                    {{- '<start_of_turn>user\n' -}}
                {%- endif -%}
                {{- 'Result of ' + (message.name or 'the function') + ': ' + (message.content | string) + '\n' -}}
                {%- if loop.last or conversation[loop.index0 + 1].role != 'tool' -%}
                    {{- '<end_of_turn>\n' -}}
                {%- endif -%}
            {%- else -%}
                {%- set role = 'model' if message.role == 'assistant' else 'user' -%}
                {{- '<start_of_turn>' + role + '\n' -}}
                {%- if role == 'user' and not state.opened -%}
                    {{- preamble -}}
                    {%- set state.opened = true -%}
                {%- endif -%}
                {%- if message.content -%}
                    {{- message.content | trim -}}
                {%- endif -%}
                {%- if message.tool_calls -%}
                    {%- if message.content -%}
                        {{- '\n' -}}
                    {%- endif -%}
                    {{- '[' -}}
                    {%- for call in message.tool_calls -%}
                        {{- call.function.name + '(' -}}
                        {%- for key, value in call.function.arguments.items() -%}
                            {{- key + '=' + (value | tojson) -}}
                            {%- if not loop.last -%}
                                {{- ', ' -}}
                            {%- endif -%}
                        {%- endfor -%}
                        {{- ')' -}}
                        {%- if not loop.last -%}
                            {{- ', ' -}}
                        {%- endif -%}
                    {%- endfor -%}
                    {{- ']' -}}
                {%- endif -%}
                {{- '<end_of_turn>\n' -}}
            {%- endif -%}
        {%- endfor -%}
        {%- if add_generation_prompt -%}
            {{- '<start_of_turn>model\n' -}}
        {%- endif -%}
        """#

    /// Whether the release's own chat template renders tools, as FunctionGemma's does.
    var templateRendersTools: Bool {
        chatTemplate.map { NFKMLXToolCallFormat.detected(inChatTemplate: $0) != nil } ?? false
    }
}
