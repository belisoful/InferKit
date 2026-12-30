//
//  NFKInferenceKeys.h
//  InferKit
//

#ifndef NFKInferenceKeys_h
#define NFKInferenceKeys_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/*!
	@header     NFKInferenceKeys
	@abstract   Well-known request input, parameter, and result output keys for generative models.
	@discussion A request's inputs and parameters are open dictionaries,
				so any control works, but a consumer and a backend must agree on names. These
				constants are the shared vocabulary for the common text-to-image, image-to-image,
				video, audio, and text-generation controls. A backend maps them to its provider's own names (steps to
				num_inference_steps, maxTokens to max_tokens, and so on) and ignores what it does not use.

				Prompts are inputs because they are conditioning content; scalar controls are
				parameters. Values are the natural types: prompts are NSString, counts and scales
				are NSNumber, an image or video input is a CGImage, a CVPixelBuffer, a texture, or
				an NFKVideoAsset, and an audio input is an NFKAudioAsset.
*/

#pragma mark Input keys (conditioning and media)

/*! The positive prompt (NSString). */
extern NSString * const NFKInputPrompt;
/*! The negative prompt, describing what to avoid (NSString). */
extern NSString * const NFKInputNegativePrompt;
/*! The source or reference image (CGImage, CVPixelBuffer, or texture). */
extern NSString * const NFKInputImage;
/*! The inpaint or region mask (CGImage, CVPixelBuffer, or texture). */
extern NSString * const NFKInputMask;
/*! Further images beside NFKInputImage (NSArray of CGImage, CVPixelBuffer, or texture), for a question
	over several frames. A vision backend attaches them in order after NFKInputImage. Introduced in
	InferKit 0.3.0. */
extern NSString * const NFKInputImages;
/*! A document for a text model to read: an NSURL to a PDF or text file, NSData holding a PDF, an
	NSString of text, or an NFKRemoteFile the service already keeps, which rides as the service's file
	reference. A chat backend attaches it to the user turn in its provider's document shape.
	Introduced in InferKit 0.3.0. */
extern NSString * const NFKInputDocument;
/*! Further documents beside NFKInputDocument (NSArray of NSURL or NSData). Introduced in InferKit 0.3.0. */
extern NSString * const NFKInputDocuments;
/*! A control map that conditions generation (a ControlNet input: edges, depth, pose, a scribble),
	CGImage, CVPixelBuffer, or texture. Distinct from NFKInputImage (the base/source) and NFKInputMask. */
extern NSString * const NFKInputControl;
/*! The source clip (NFKVideoAsset). */
extern NSString * const NFKInputVideo;
/*! The image a generated clip ends on (CGImage, CVPixelBuffer, or texture). NFKInputImage is the
	first frame; the two together ask for an interpolation. Introduced in InferKit 0.4.0. */
extern NSString * const NFKInputLastFrame;
/*! Points that condition a 3D-generation backend (NFKPointCloud), in place of the points the backend
	would sample itself, for a backend that builds its object from a point cloud. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKInputPointCloud;
/*! A recording of the voice a speech service should speak in (NFKAudioAsset, or NSData holding an
	encoded file), for a service that clones a voice from a clip. Introduced in InferKit 0.4.0. */
extern NSString * const NFKInputVoiceReference;
/*! The text after the gap a fill-in-the-middle model writes into (NSString); NFKInputPrompt is the
	text before it. Introduced in InferKit 0.4.0. */
extern NSString * const NFKInputSuffix;
/*! The source audio: an NFKAudioAsset, or NSData holding an encoded audio file such as a WAV. NSData
	is always an encoded file. Samples that have no file travel in an NFKAudioAsset built from them
	(audioAssetWithPCMData:sampleRate:channelCount:), which every backend reads. The InferKitMLX audio
	backends and a live stream's unit also take an AVAudioPCMBuffer, which states its own format. */
extern NSString * const NFKInputAudio;
/*! Further clips beside NFKInputAudio (NSArray, each element in a form NFKInputAudio takes), for a
	question over several recordings. An audio backend attaches them in order after NFKInputAudio.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKInputAudios;
/*! The chat messages, an OpenAI-style array of {role, content} dictionaries (NSArray). A text
	backend uses this when present, otherwise it wraps NFKInputPrompt as one user message. */
extern NSString * const NFKInputMessages;
/*! The lyrics a music-generation backend sings (NSString). Structure tags such as [verse] or
	[chorus] each go on their own line. Distinct from NFKInputPrompt, which describes the music.
	Introduced in InferKit 0.2.0. */
extern NSString * const NFKInputLyrics;
/*! The state a decision model judges (NSString, or a JSON-serializable NSDictionary or NSArray): a
	message, a record, a conversation. A decision backend reads NFKInputPrompt, then NFKInputMessages,
	when this key is absent. Introduced in InferKit 0.4.0. */
extern NSString * const NFKInputState;
/*! The typed questions a decision model answers about NFKInputState (NSDictionary keyed by the
	caller's question identifiers, each an NFKDecisionQuestion or its dictionaryRepresentation). The
	answers come back under NFKOutputAnswers under the same keys. Introduced in InferKit 0.4.0. */
extern NSString * const NFKInputQuestions;

#pragma mark Parameter keys (scalar controls)

/*! The random seed for reproducibility (NSNumber). */
extern NSString * const NFKParameterSeed;
/*! The number of diffusion steps (NSNumber). */
extern NSString * const NFKParameterSteps;
/*! The classifier-free guidance scale (NSNumber). */
extern NSString * const NFKParameterGuidanceScale;
/*! The image-to-image denoising strength, 0 to 1 (NSNumber). */
extern NSString * const NFKParameterStrength;
/*! Where a frame interpolator places its frame between two frames, from 0 at the first to 1 at the second
	(NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterTimestep;
/*! Each loaded adapter's strength for this request (NSArray of NSNumber), in the order of the
	NFKModelLoadOptionAdapters load option. A request without it runs at the strengths set at load.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterAdapterStrengths;
/*! The output width in pixels (NSNumber). */
extern NSString * const NFKParameterWidth;
/*! The output height in pixels (NSNumber). */
extern NSString * const NFKParameterHeight;
/*! The tools a text model may call (NSArray of NSDictionary), each {name, description, parameters}
	with parameters a JSON Schema object. A backend wraps them in its provider's wire shape and returns
	what the model called under NFKOutputToolCalls. Introduced in InferKit 0.3.0. */
extern NSString * const NFKParameterTools;
/*! MCP servers the provider calls itself while answering (NSArray of NSDictionary), each {url, name}
	and optionally {authorizationToken, allowedTools (NSArray of NSString), description}. The
	provider reaches the URL, so it must be public and served over HTTPS, as an NFKInferenceServer
	behind a tunnel is. NFKAnthropicBackend sends them through Claude's MCP connector and
	NFKRemoteResponsesBackend as Responses mcp tools that need no approval, and
	NFKGeminiInteractionsBackend as mcp_server tools; what the service ran
	comes back under NFKOutputServerToolResults. A backend without a connector ignores the key.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterMCPServers;
/*! The skills a hosted agent may load while answering (NSArray of NSDictionary), each {id, version?,
	source?}: a skill's identifier from NFKRemoteSkillStore (NFKRemoteSkill.skillReference writes the
	entry), the version to pin (the newest when absent), and anthropic for one of Anthropic's own (custom
	when absent). An entry that carries a type is already in its service's shape and passes through,
	which is how a built-in skill is named ({type: anthropic, skill_id: xlsx} on Anthropic,
	{type: builtin, name: office/pdf} on Perplexity). NFKAnthropicBackend sends them as container.skills
	with a code-execution tool when the request names none, and NFKRemoteResponsesBackend in its
	Perplexity dialect as skills. A backend without skills ignores the key. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterSkills;
/*! A JSON Schema (NSDictionary) the text reply must conform to. The backend asks the provider for it
	in the provider's way and returns the parsed reply under NFKOutputStructured. Introduced in
	InferKit 0.3.0. */
extern NSString * const NFKParameterJSONSchema;
/*! The shape a text reply must take (NSString): "json" constrains sampling to well-formed JSON with
	an object or array root, "json-object" to an object, "json-array" to an array. An on-device
	backend enforces it through a grammar mask (NFKJSONConstraint); the parsed reply rides under
	NFKOutputStructured. Introduced in InferKit 0.3.1. */
extern NSString * const NFKParameterOutputFormat;
/*! The strings a text reply must be exactly one of (NSArray of NSString), enforced through a grammar
	mask on device (NFKChoiceConstraint). Introduced in InferKit 0.3.1. */
extern NSString * const NFKParameterChoices;
/*! How many frames a chat backend samples from NFKInputVideo, evenly spaced, to show a vision model
	(NSNumber; default 8). Introduced in InferKit 0.3.0. */
extern NSString * const NFKParameterVideoFrameCount;
/*! Asks a chat model to answer in speech as well as text (NSDictionary {voice, format}; format wav by
	default). The spoken reply comes back as an NFKAudioAsset under NFKOutputAudio beside the text.
	Introduced in InferKit 0.3.0. */
extern NSString * const NFKParameterAudioOutput;
/*! The number of outputs to generate (NSNumber). */
extern NSString * const NFKParameterSampleCount;
/*! The number of video frames to generate (NSNumber). */
extern NSString * const NFKParameterFrameCount;
/*! The output frame rate in frames per second (NSNumber). The value sets the rate the output movie is
	written at. A model conditioned on frame rate (LTX-Video) also generates its motion at that rate. */
extern NSString * const NFKParameterFramesPerSecond;
/*! The output duration in seconds (NSNumber). */
extern NSString * const NFKParameterDurationSeconds;
/*! The output aspect ratio as width:height (NSString), for example "16:9". A backend whose service
	takes a ratio rather than a size reads it; one that takes a size derives the ratio from
	NFKParameterWidth and NFKParameterHeight when it is absent. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterAspectRatio;
/*! The output resolution tier (NSString), for example "720p" or "1080p", for a service that names
	tiers rather than sizes. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterResolution;
/*! Whether a video service generates a soundtrack with the clip (NSNumber, BOOL). Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKParameterGenerateAudio;
/*! What a video request does with its source clip (NSString): NFKVideoOperationEdit or
	NFKVideoOperationExtend. Absent, the request generates a new clip. The source is NFKInputVideo or
	NFKParameterSourceVideoIdentifier. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterVideoOperation;
/*! The service's identifier of a clip it generated earlier (NSString), the source an edit or an
	extension reads where the service takes an identifier rather than a file. Introduced in InferKit
	0.4.0. */
extern NSString * const NFKParameterSourceVideoIdentifier;

/*! Whether a transcription names who speaks in each segment (NSNumber, BOOL). The speaker lands on
	NFKAudioSegment.speaker. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterSpeakerDiarization;
/*! Whether a transcription times each word (NSNumber, BOOL). The words come back under NFKOutputWords.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterWordTimestamps;
/*! Terms a transcription should favor: names, jargon, product words (NSArray of NSString). Each
	backend sends them as its service's keyword or context-bias list. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterVocabulary;

/*! Whether a text model cites the documents it was given (NSNumber, BOOL). The citations come back
	under NFKOutputCitations. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterCitations;

/*! The identifier of an earlier reply the request continues from (NSString): the Responses API's
	previous_response_id, Gemini's previous_interaction_id. The service keeps the history, so the
	request carries only the new turn. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterPreviousResponseIdentifier;
/*! A caller-chosen name for the conversation the request belongs to (NSString). NFKBalancedBackend
	sends a conversation's requests to one server, where a backend that keeps its prompt between
	requests reuses it. OpenAI-compatible services and the Responses API read it as prompt_cache_key,
	and NFKInferenceServer's chat and Responses routes read prompt_cache_key into it. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKParameterConversationKey;
/*! The longest a service keeps the request's cached prompt prefix (NSString): OpenAI's
	prompt_cache_retention, in_memory or 24h, on both its chat and Responses routes for the models
	before GPT-5.6. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterPromptCacheRetention;
/*! The least time each cache breakpoint the request writes lives (NSString): OpenAI's
	prompt_cache_options.ttl, 30m (the default) or 12h, the latter on the Responses route only, for
	GPT-5.6 and later. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterPromptCacheTTL;
/*! Whether the service places a cache breakpoint itself (NSString): OpenAI's prompt_cache_options.mode,
	implicit (the default) or explicit, which writes only the breakpoints the request's content parts
	carry as prompt_cache_breakpoint. GPT-5.6 and later. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterPromptCacheMode;
/*! Whether the request only writes its prompt prefix into the cache and generates nothing (NSNumber,
	BOOL): OpenAI's prompt_cache_options.prewarm, on the Responses route only, for GPT-5.6 and later.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterPromptCachePrewarm;

/*! Edits the source clip according to the prompt. Introduced in InferKit 0.4.0. */
extern NSString * const NFKVideoOperationEdit;
/*! Continues the source clip according to the prompt. Introduced in InferKit 0.4.0. */
extern NSString * const NFKVideoOperationExtend;
/*! The amount of motion for image-to-video, 0 to 1 (NSNumber). */
extern NSString * const NFKParameterMotionScale;
/*! The output audio sample rate in hertz (NSNumber). */
extern NSString * const NFKParameterSampleRate;
/*! The output audio channel count (NSNumber), e.g. 1 for mono, 2 for stereo. */
extern NSString * const NFKParameterChannelCount;
/*! The voice a speech model speaks in (NSString): an identifier from the model's own voice list, which
	its `voice` option's choices give where the model lists its voices. A remote speech service takes
	its own voice name. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterVoice;
/*! The width an embedding is returned at (NSNumber, an integer): a Matryoshka embedding is truncated to
	it and normalized again. Absent means the model's full width. Its string is "dimensions", the name an
	OpenAI-compatible embeddings endpoint reads, so a remote embedder sends it as is. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKParameterEmbeddingDimensions;

/*! The transcript a live transcription holds past its final text (NSString): the words a recognizer has
	heard but may still revise. Each unit's result carries the whole tentative transcript, which replaces
	the one before; a span that becomes final arrives under NFKOutputSegments and leaves it. Introduced
	in InferKit 0.4.0. */
extern NSString * const NFKOutputTentativeText;
/*! The language the input is in (NSString, a BCP-47 tag such as "en", "de", or "pt-BR"). Absent
	means the engine detects it, which every translator here can do. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterSourceLanguage;
/*! The language to produce (NSString, a BCP-47 tag). A translation backend requires it. Introduced
	in InferKit 0.4.0. */
extern NSString * const NFKParameterTargetLanguage;

#pragma mark Parameter keys (text generation)

/*! The sampling temperature (NSNumber). 0 selects the most likely token (greedy). */
extern NSString * const NFKParameterTemperature;
/*! The nucleus-sampling probability mass to keep, 0 to 1 (NSNumber). Sampling draws from the
	smallest set of tokens whose probabilities sum to this value. */
extern NSString * const NFKParameterTopP;
/*! The top-k sampling cutoff (NSNumber). Sampling draws from the k most likely tokens; 0 disables
	the cutoff. When both topK and topP are set, topK applies first. */
extern NSString * const NFKParameterTopK;
/*! The maximum number of tokens to generate (NSNumber). */
extern NSString * const NFKParameterMaxTokens;
/*! The penalty on tokens the prompt or the reply already holds (NSNumber above 0): a positive score
	is divided by it and a negative one multiplied. 1 disables it; values above 1 penalize more. */
extern NSString * const NFKParameterRepetitionPenalty;
/*! The stop sequences (NSArray<NSString *>; an in-process backend also takes a lone NSString).
	Generation ends at the first one the output reaches, and the output does not hold it. An empty
	string stops nothing. */
extern NSString * const NFKParameterStopSequences;
/*! How much the model reasons before it answers (NSString): NFKReasoningEffortLight,
	NFKReasoningEffortModerate, or NFKReasoningEffortDeep. A backend maps the three to its provider's
	control, which may be a named level or a token budget. Any other string passes through, so a
	caller reaches a level only one provider names. A backend that cannot reason refuses the key
	rather than answering without it. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterReasoningEffort;
/*! How long a reasoning model may keep working on one turn (NSString, in the service's own form):
	OpenAI's persistent reasoning, reasoning.experimental.persistent.deadline, where "24h" is the one
	value the service takes. The turn runs as a background job the backend polls, with the service's
	clock tool, which the service answers itself. The service refuses it beside
	NFKParameterReasoningEffort. A continuation repeats it,
	since the service reads the setting from each request. The turn's deadline comes back under
	NFKOutputReasoningDeadline, and a turn the deadline cut short ends with NFKFinishReasonDeadline.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterReasoningDeadline;
/*! Whether the request restarts the turn's NFKParameterReasoningDeadline window (NSNumber, BOOL): a
	configuration_update input item, after the request's input, that sets the deadline again. Without
	NFKParameterReasoningDeadline the key sends nothing. Introduced in InferKit 0.4.0. */
extern NSString * const NFKParameterRenewsReasoningDeadline;

/*! The least reasoning: a short chain, for a question that needs little of it. */
extern NSString * const NFKReasoningEffortLight;
/*! The middle level, between NFKReasoningEffortLight and NFKReasoningEffortDeep. */
extern NSString * const NFKReasoningEffortModerate;
/*! The most reasoning: a long chain, for a question worth the tokens. */
extern NSString * const NFKReasoningEffortDeep;

#pragma mark Output keys

/*! The generated image (CGImage, CVPixelBuffer, or texture, as the backend produces it). */
extern NSString * const NFKOutputImage;
/*! Every image a request generated (NSArray of CGImage, CVPixelBuffer, or texture), present when there is more
	than one; NFKOutputImage holds the first. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputImages;
/*! The generated clip (NFKVideoAsset). */
extern NSString * const NFKOutputVideo;
/*! Every clip a request generated (NSArray of NFKVideoAsset), present when there is more than one;
	NFKOutputVideo holds the first. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputVideos;
/*! Each transcribed word with its time span (NSArray of NFKAudioSegment, the word as the label).
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputWords;
/*! The sources a reply cites (NSArray of NSDictionary). Each entry carries "text" (the cited span
	or the claim it supports) and whichever of "url", "title", "documentIndex", "start", and "end"
	the service reports, with the service's own record under "raw". Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputCitations;
/*! The tools the service ran itself while answering: web search, code execution, a fetch (NSArray of
	NSDictionary {name, input, output}). Distinct from NFKOutputToolCalls, which the caller runs.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputServerToolResults;
/*! The service's identifier for the reply (NSString), which a later request names under
	NFKParameterPreviousResponseIdentifier to continue from it. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputResponseIdentifier;
/*! The generated audio (NFKAudioAsset). A streamed synthesis reports the NSData received so far in its
	partial results, and a live stream's unit may hold an AVAudioPCMBuffer. */
extern NSString * const NFKOutputAudio;
/*! A generated alpha matte or mask (CVPixelBuffer, texture, or CGImage), separate from the image. */
extern NSString * const NFKOutputMask;
/*! The generated text (NSString). */
extern NSString * const NFKOutputText;
/*! A structured result keyed by field name (NSDictionary): the fields a backend generating to a
	schema filled, or the named readings an engine produced that have no key of their own. */
extern NSString * const NFKOutputStructured;
/*! The NFKOutputStructured field a reranker writes: one relevance score per candidate, in the candidates' order
	(NSArray<NSNumber *>). A higher score is more relevant. A reranker reads the query under NFKInputPrompt and the
	candidates under NFKInputDocuments, as NSStrings. Introduced in InferKit 0.4.0. */
extern NSString * const NFKRerankScores;
/*! The NFKOutputStructured field a reranker writes: the candidates' indices from most relevant to least
	(NSArray<NSNumber *>). Equal scores keep the candidates' order. Introduced in InferKit 0.4.0. */
extern NSString * const NFKRerankRankedIndices;
/*! A feature embedding vector (NSArray<NSNumber *> of floats), for a model that encodes an image or
    text into a shared representation. An encoder that L2-normalizes returns a unit vector, so a
    consumer compares two embeddings by dot product. */
extern NSString * const NFKOutputEmbedding;
/*! The tool calls a text model made (NSArray of NSDictionary), each {id, name, arguments} with
	arguments the parsed argument object, beside argumentsJSON, the provider's own text of it. Present
	only when the model called a tool. Introduced in InferKit 0.3.0. */
extern NSString * const NFKOutputToolCalls;
/*! The reply as a message to append to the conversation for the next turn (NSDictionary), in the
	OpenAI chat shape NFKInputMessages takes: role "assistant", the text under content, and each call
	under tool_calls. The backend's own record of the turn rides under NFKMessageMetadataKey, so the
	same backend replays it exactly (Anthropic's thinking signatures, Gemini's thought steps) while
	any other backend reads the plain fields. A backend that omits it is served by
	+[NFKToolMessages assistantMessageForResult:], which builds the plain fields from the text and
	NFKOutputToolCalls. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputAssistantMessage;
/*! The whole conversation after a tool loop (NSArray of NSDictionary, the NFKInputMessages shape):
	the request's messages, each assistant turn, and each tool result, ending with the final reply.
	A caller continues the conversation by appending a user turn to it. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputMessages;
/*! The tools a tool loop ran, in the order it ran them (NSArray<NFKToolInvocation *>). Each carries
	the call, the tool's result, and the outputs the tool produced for the application, such as the
	audio a speech tool generated. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputToolInvocations;
/*! YES (NSNumber) when a tool loop stopped at its turn limit while the model was still calling
	tools. The calls of that last turn are under NFKOutputToolCalls, not run. Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKOutputToolTurnLimitReached;
/*! Detected objects (NSArray<NFKDetection *>), for an object-detection backend. Each box is normalized
    to the input image. */
extern NSString * const NFKOutputDetections;
/*! Located landmarks (NSArray<NFKKeypoint *>), for a pose-estimation backend. Each position is
    normalized to the input image. */
extern NSString * const NFKOutputPose;
/*! Predicted classes (NSArray<NFKClassification *>), for a classification or tagging backend, ordered
    most-confident first. */
extern NSString * const NFKOutputClassifications;
/*! Time spans (NSArray<NFKAudioSegment *>), for a backend that locates events over time (voice-activity
    or sound-event detection), or for a speech recognizer, whose spans carry their transcript as the label. */
extern NSString * const NFKOutputSegments;
/*! The language the input is in (NSString, the code the backend's model names it by, such as "en"),
    as a speech recognizer detected it or was told it under NFKParameterSourceLanguage. Introduced in
    InferKit 0.4.0. */
extern NSString * const NFKOutputLanguage;

/*! A transcribed performance (NFKMIDISequence), for a music-transcription backend that turns audio
    into notes. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputMIDI;
/*! The beats of a track (NSArray<NFKMusicBeat *>), ordered in time, for a music-structure backend.
    Its functional sections come back as NFKAudioSegments under NFKOutputSegments. Introduced in
    InferKit 0.4.0. */
extern NSString * const NFKOutputBeats;
/*! The estimated tempo in beats per minute (NSNumber), beside NFKOutputBeats. Introduced in
    InferKit 0.4.0. */
extern NSString * const NFKOutputTempo;

/*! A generated object (NFKMesh), for a 3D-generation backend that turns an image or a prompt into a
    triangle mesh. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputMesh;
/*! The objects of a generated scene (NSArray<NFKMesh *>), one mesh an object in the scene's frame, for a
	3D-generation backend that turns an image into several objects. The backend's NFKOutputMesh holds
	them merged. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputMeshes;

/*! Generated Gaussians (NFKGaussianSplats), for a 3D-generation backend that turns an image or a
    prompt into a Gaussian splatting scene. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputGaussianSplats;

/*! Generated points (NFKPointCloud), for a 3D-generation backend that samples a point cloud on the way
	to its object. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputPointCloud;

/*! A decision model's typed answers (NSDictionary of NFKDecisionAnswer keyed as NFKInputQuestions
	was), for a backend that judges a state rather than generating text. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputAnswers;

/*! The reasoning a model showed before its answer (NSString), separate from the answer under
	NFKOutputText. Present only where the provider returns it; a provider that hides its reasoning
	reports the tokens it spent under NFKOutputUsage and nothing here. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputReasoning;
/*! The turn's NFKParameterReasoningDeadline as the service reports it (NSDictionary of NSString, each
	time in ISO 8601 UTC): "deadline", the cutoff; "reason", why the service set it (OpenAI's activated,
	turn_start, or updated); and "currentTime", the latest time the service gave the model. Present when
	the reply carries any of them. A reply without "deadline" leaves the earlier cutoff in force.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputReasoningDeadline;

/*! What the turn cost in tokens (NSDictionary of NSNumber keyed by NFKUsageInputTokens,
	NFKUsageCachedTokens, NFKUsageOutputTokens, and NFKUsageReasoningTokens). A backend fills the
	counts its provider reports and leaves the rest out, so a caller reads a key that is present
	rather than trusting a zero. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputUsage;

/*! Why a text run stopped, one of the NFKFinishReason values, where the backend knows (NSString). A
	remote backend reads it from its provider's own stop value; a value none of these names, such as
	Anthropic's pause_turn or Gemini's OTHER, leaves the output absent. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputFinishReason;
/*! "stop": the model ended its turn. */
extern NSString * const NFKFinishReasonStop;
/*! "length": the reply reached its token limit, NFKParameterMaxTokens or the model's own. */
extern NSString * const NFKFinishReasonLength;
/*! "stop_sequence": a stop sequence the request named ended the reply. A provider that reports one value
	for both reports NFKFinishReasonStop. */
extern NSString * const NFKFinishReasonStopSequence;
/*! "tool_calls": the model stopped to call the tools under NFKOutputToolCalls. */
extern NSString * const NFKFinishReasonToolCalls;
/*! "content_filter": the provider withheld or cut the reply. */
extern NSString * const NFKFinishReasonContentFilter;
/*! "deadline": the turn reached its NFKParameterReasoningDeadline before the model finished.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKFinishReasonDeadline;

/*! The tokens the request cost, the cached ones included (NSNumber). */
extern NSString * const NFKUsageInputTokens;
/*! How many of the input tokens were served from the provider's cache (NSNumber). */
extern NSString * const NFKUsageCachedTokens;
/*! How many of the input tokens were written to the provider's cache, where it charges for that (NSNumber).
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKUsageCacheWriteTokens;
/*! How many of NFKUsageCacheWriteTokens were written for the provider's longer retention, which costs more: one
	hour at Anthropic, twelve at OpenAI (NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKUsageLongCacheWriteTokens;
/*! The tokens the reply cost, the reasoning ones included (NSNumber). */
extern NSString * const NFKUsageOutputTokens;
/*! How many of the output tokens went to reasoning (NSNumber). */
extern NSString * const NFKUsageReasoningTokens;

/*! What the run cost in money, where the provider's reply states it (NSDictionary keyed by NFKCostAmount,
	NFKCostCurrency, NFKCostBasis, and NFKCostIsPartial). OpenRouter, xAI, Perplexity's Agent API, and Black
	Forest Labs state one. A run whose provider states no cost leaves the output absent, which does not mean
	it was free. Introduced in InferKit 0.4.0. */
extern NSString * const NFKOutputCost;
/*! The amount in the currency's main unit, dollars and not cents (NSNumber). It is an NSDecimalNumber as a
	backend reports it, so amounts add up exactly. Introduced in InferKit 0.4.0. */
extern NSString * const NFKCostAmount;
/*! The ISO currency code, upper case (NSString). Introduced in InferKit 0.4.0. */
extern NSString * const NFKCostCurrency;
/*! How far the amount can be trusted, one of the NFKCostBasis values (NSString). Introduced in InferKit
	0.4.0. */
extern NSString * const NFKCostBasis;
/*! "charged": what the provider says it charged the account for the run. */
extern NSString * const NFKCostBasisCharged;
/*! "list_price": the provider's published price for the run. An account's discounts can make its invoice
	lower. */
extern NSString * const NFKCostBasisListPrice;
/*! "estimated": worked out from prices and counts. */
extern NSString * const NFKCostBasisEstimated;
/*! YES when part of the spend is missing from the amount (NSNumber), as when one turn of a tool run states
	no cost. Absent otherwise. Introduced in InferKit 0.4.0. */
extern NSString * const NFKCostIsPartial;

/*! The family of the loaded model, such as "qwen3" or "whisper" (NSString). The NFKModelInfo* keys
	describe a backend's loaded model under modelInfo; a backend fills the ones it knows and leaves
	the rest out. Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoArchitecture;
/*! The loaded model's parameter count (NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoParameterCount;
/*! The bytes the loaded weights occupy in memory (NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoWeightBytes;
/*! The bytes the loaded model's files occupy on disk (NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoStorageBytes;
/*! The type the weights compute in: "float32", "float16", or "bfloat16" (NSString). Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKModelInfoPrecision;
/*! The bits per quantized weight, present only for a quantized model (NSNumber). Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKModelInfoQuantizationBits;
/*! The weights that share one quantization scale (NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoQuantizationGroupSize;
/*! The most tokens one sequence holds, prompt and reply together (NSNumber). Introduced in
	InferKit 0.4.0. */
extern NSString * const NFKModelInfoContextLength;
/*! The key-value cache bytes one token adds to a sequence (NSNumber). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoKeyValueBytesPerToken;
/*! The Core ML compute units the model loaded with: "cpu_only", "cpu_and_gpu", "all", or
	"cpu_and_neural_engine" (NSString). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoComputeUnits;
/*! The version the model declares (NSString). Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoVersion;
/*! The bytes the model held in memory after it last loaded, as the backend measured them (NSNumber). It
	describes the model, so it stays after an unload; the backend's residentByteCount reads 0 then.
	Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoResidentBytes;
/*! The most the runtime's memory rose above its level before the load while the model last loaded
	(NSNumber), the backend's peakByteCount. Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoPeakBytes;
/*! How the loaded model holds its weights, an NFKModelResidency* string such as "paged" or "staged"
	(NSString). It is the residency the load resolved to, so an automatic load reports what it chose.
	The backend's loadOptionValues keep the residency it was asked for. Introduced in InferKit 0.4.0. */
extern NSString * const NFKModelInfoResidency;

NS_ASSUME_NONNULL_END

#endif /* NFKInferenceKeys_h */
