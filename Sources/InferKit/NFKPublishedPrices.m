//
//  NFKPublishedPrices.m
//  InferKit
//
//  Each list names the page it was read on and the day. A list is replaced whole when its page is read
//  again, and its day moves with it. The standard tier of text models alone: another tier, a batch, or a
//  model that charges for pictures or sound has no entry, so it is never priced as text.
//

#import "NFKPublishedPrices.h"

// Columns: model, first day, { input, cached input, cache write, long cache write, output }, longest prompt
// those cover, and the same five for a longer one. An entry without prices is a release the page does not
// price and that does not cost what its undated name does.

static const NFKPublishedPrice NFKOpenAIPrices[] = {
	{ "gpt-6.3-astra", NULL, { "8.00", "0.40", "10.00", "20.00", "40.00" }, 272000, { "16.00", "0.80", "20.00", "40.00", "60.00" } },
	{ "gpt-6.2-sol", NULL, { "2.00", "0.10", "2.50", "5.00", "10.00" }, 272000, { "4.00", "0.20", "5.00", "10.00", "15.00" } },
	{ "gpt-6.1-terra", NULL, { "1.00", "0.05", "1.25", "2.50", "5.00" }, 272000, { "2.00", "0.10", "2.50", "5.00", "7.50" } },
	{ "gpt-6-luna", NULL, { "0.10", "0.01", "0.125", "0.25", "0.50" }, 272000, { "0.20", "0.02", "0.25", "0.50", "0.75" } },
	{ "gpt-6.2-astra", NULL, { "8.00", "0.40", "10.00", "20.00", "40.00" }, 272000, { "16.00", "0.80", "20.00", "40.00", "60.00" } },
	{ "gpt-6-astra", NULL, { "10.00", "1.00", "12.50", "25.00", "50.00" }, 272000, { "20.00", "2.00", "25.00", "50.00", "75.00" } },
	{ "gpt-6.1-sol", NULL, { "2.00", "0.10", "2.50", "5.00", "10.00" }, 272000, { "4.00", "0.20", "5.00", "10.00", "15.00" } },
	{ "gpt-6-sol", NULL, { "2.00", "0.20", "2.50", "5.00", "10.00" }, 272000, { "4.00", "0.40", "5.00", "10.00", "15.00" } },
	{ "gpt-5.6-sol", NULL, { "5.00", "0.50", "6.25", "12.50", "30.00" }, 272000, { "10.00", "1.00", "12.50", "25.00", "45.00" } },
	{ "gpt-5.6-terra", NULL, { "2.00", "0.20", "2.50", "5.00", "12.00" }, 272000, { "4.00", "0.40", "5.00", "10.00", "18.00" } },
	{ "gpt-5.6-luna", NULL, { "0.20", "0.02", "0.25", "0.50", "1.20" }, 272000, { "0.40", "0.04", "0.50", "1.00", "1.80" } },
	{ "gpt-5.5", NULL, { "5.00", "0.50", NULL, NULL, "30.00" }, 272000, { "10.00", "1.00", NULL, NULL, "45.00" } },
	{ "gpt-5.5-pro", NULL, { "30.00", NULL, NULL, NULL, "180.00" }, 272000, { "60.00", NULL, NULL, NULL, "270.00" } },
	{ "gpt-5.4", NULL, { "2.50", "0.25", NULL, NULL, "15.00" }, 272000, { "5.00", "0.50", NULL, NULL, "22.50" } },
	{ "gpt-5.4-pro", NULL, { "30.00", NULL, NULL, NULL, "180.00" }, 272000, { "60.00", NULL, NULL, NULL, "270.00" } },
	{ "gpt-5.4-mini", NULL, { "0.75", "0.075", NULL, NULL, "4.50" } },
	{ "gpt-5.4-nano", NULL, { "0.20", "0.02", NULL, NULL, "1.25" } },
	{ "gpt-5.2", NULL, { "1.75", "0.175", NULL, NULL, "14.00" } },
	{ "gpt-5.2-pro", NULL, { "21.00", NULL, NULL, NULL, "168.00" } },
	{ "gpt-5.1", NULL, { "1.25", "0.125", NULL, NULL, "10.00" } },
	{ "gpt-4.1", NULL, { "2.00", "0.50", NULL, NULL, "8.00" } },
	{ "gpt-4.1-mini", NULL, { "0.40", "0.10", NULL, NULL, "1.60" } },
	{ "gpt-4o", NULL, { "2.50", "1.25", NULL, NULL, "10.00" } },
	{ "gpt-4o-2024-05-13", NULL, { NULL, NULL, NULL, NULL, NULL } },
	{ "gpt-4o-mini", NULL, { "0.15", "0.075", NULL, NULL, "0.60" } },
};

static const NFKPublishedPrice NFKAnthropicPrices[] = {
	{ "claude-fable-5-2", NULL, { "8", "0.20", "10", "16", "40" } },
	{ "claude-mythos-5-2", NULL, { "8", "0.20", "10", "16", "40" } },
	{ "claude-fable-5-1", NULL, { "10", "0.25", "12.50", "20", "50" } },
	{ "claude-mythos-5-1", NULL, { "10", "0.25", "12.50", "20", "50" } },
	{ "claude-fable-5", NULL, { "10", "1", "12.50", "20", "50" } },
	{ "claude-mythos-5", NULL, { "10", "1", "12.50", "20", "50" } },
	{ "claude-opus-5-6", NULL, { "4", "0.20", "5", "8", "20" } },
	{ "claude-opus-5-5", NULL, { "4", "0.20", "5", "8", "20" } },
	{ "claude-opus-5", NULL, { "5", "0.50", "6.25", "10", "25" } },
	{ "claude-opus-4-8", NULL, { "5", "0.50", "6.25", "10", "25" } },
	{ "claude-opus-4-7", NULL, { "5", "0.50", "6.25", "10", "25" } },
	{ "claude-opus-4-6", NULL, { "5", "0.50", "6.25", "10", "25" } },
	{ "claude-opus-4-5", NULL, { "5", "0.50", "6.25", "10", "25" } },
	{ "claude-opus-4-1", NULL, { "15", "1.50", "18.75", "30", "75" } },
	{ "claude-opus-4", NULL, { "15", "1.50", "18.75", "30", "75" } },
	{ "claude-sonnet-5-6", NULL, { "2", "0.10", "2.50", "4", "10" } },
	{ "claude-sonnet-5-5", NULL, { "2", "0.10", "2.50", "4", "10" } },
	{ "claude-sonnet-5", NULL, { "2", "0.20", "2.50", "4", "10" } },
	{ "claude-sonnet-4-6", NULL, { "3", "0.30", "3.75", "6", "15" } },
	{ "claude-sonnet-4-5", NULL, { "3", "0.30", "3.75", "6", "15" } },
	{ "claude-sonnet-4", NULL, { "3", "0.30", "3.75", "6", "15" } },
	{ "claude-haiku-4-5", NULL, { "1", "0.10", "1.25", "2", "5" } },
	{ "claude-haiku-5-5", NULL, { "0.10", "0.01", "0.125", "0.20", "0.50" }, 100000, { "0.50", "0.05", "0.625", "1", "2.50" } },
};

// xAI charges the higher price from 200,000 tokens on, the others above their threshold.
static const NFKPublishedPrice NFKXAIPrices[] = {
	{ "grok-4.7", NULL, { "2.00", "0.50", NULL, NULL, "6.00" }, 199999, { "4.00", "1.00", NULL, NULL, "12.00" } },
	{ "grok-4.6", NULL, { "2.00", "0.50", NULL, NULL, "6.00" }, 199999, { "4.00", "1.00", NULL, NULL, "12.00" } },
	{ "grok-4.5", NULL, { "2.00", "0.30", NULL, NULL, "6.00" }, 199999, { "4.00", "0.60", NULL, NULL, "12.00" } },
	{ "grok-4.3", NULL, { "1.25", "0.20", NULL, NULL, "2.50" }, 199999, { "2.50", "0.40", NULL, NULL, "5.00" } },
	{ "grok-4.20-multi-agent-0309", NULL, { "1.25", "0.20", NULL, NULL, "2.50" }, 199999, { "2.50", "0.40", NULL, NULL, "5.00" } },
	{ "grok-4.20-0309-reasoning", NULL, { "1.25", "0.20", NULL, NULL, "2.50" }, 199999, { "2.50", "0.40", NULL, NULL, "5.00" } },
	{ "grok-4.20-0309-non-reasoning", NULL, { "1.25", "0.20", NULL, NULL, "2.50" }, 199999, { "2.50", "0.40", NULL, NULL, "5.00" } },
};

static const NFKPublishedPrice NFKGeminiPrices[] = {
	{ "gemini-4-carbon", NULL, { "4.00", "0.20", NULL, NULL, "20.00" } },
	{ "gemini-4-neon", NULL, { "3.00", "0.15", NULL, NULL, "15.00" } },
	{ "gemini-helium", NULL, { "1.50", "0.075", NULL, NULL, "7.50" } },
	{ "gemini-4-hydrogen", NULL, { "1.50", "0.075", NULL, NULL, "7.50" } },
	{ "gemini-3.8-flash", NULL, { "0.75", "0.075", NULL, NULL, "3.75" } },
	{ "gemini-3.8-flash", "2027-01-01", { "1.50", "0.15", NULL, NULL, "7.50" } },
	{ "gemini-3.6-flash", NULL, { "0.75", "0.075", NULL, NULL, "3.75" } },
	{ "gemini-3.6-flash", "2027-01-01", { "1.50", "0.15", NULL, NULL, "7.50" } },
	{ "gemini-3.5-flash-lite", NULL, { "0.30", "0.03", NULL, NULL, "2.50" } },
	{ "gemini-3.1-pro-preview", NULL, { "2.00", "0.20", NULL, NULL, "12.00" }, 200000, { "4.00", "0.40", NULL, NULL, "18.00" } },
};

// The peak price. The page halves it outside 01:00-04:00 and 06:00-10:00 UTC on working days.
static const NFKPublishedPrice NFKDeepSeekPrices[] = {
	{ "deepseek-flash", NULL, { "0.3", "0.006", NULL, NULL, "1.2" } },
	{ "deepseek-v4-pro", NULL, { "1.32", "0.044", NULL, NULL, "3.96" } },
};

static const NFKPublishedPriceList NFKPriceLists[] = {
	{ "openai", "https://developers.openai.com/api/docs/pricing", "2026-12-28", NFKOpenAIPrices, sizeof(NFKOpenAIPrices) / sizeof(NFKOpenAIPrices[0]) },
	{ "anthropic", "https://platform.claude.com/docs/en/about-claude/pricing", "2026-12-28", NFKAnthropicPrices, sizeof(NFKAnthropicPrices) / sizeof(NFKAnthropicPrices[0]) },
	{ "xai", "https://docs.x.ai/developers/models", "2026-12-28", NFKXAIPrices, sizeof(NFKXAIPrices) / sizeof(NFKXAIPrices[0]) },
	{ "gemini", "https://ai.google.dev/gemini-api/docs/pricing", "2026-12-28", NFKGeminiPrices, sizeof(NFKGeminiPrices) / sizeof(NFKGeminiPrices[0]) },
	{ "deepseek", "https://api-docs.deepseek.com/quick_start/pricing", "2026-12-28", NFKDeepSeekPrices, sizeof(NFKDeepSeekPrices) / sizeof(NFKDeepSeekPrices[0]) },
};

const NFKPublishedPriceList *NFKPublishedPriceLists(size_t *count)
{
	*count = sizeof(NFKPriceLists) / sizeof(NFKPriceLists[0]);
	return NFKPriceLists;
}

const NFKPublishedPriceList *NFKPublishedPriceListForProvider(NSString *identifier)
{
	size_t count = 0;
	const NFKPublishedPriceList *lists = NFKPublishedPriceLists(&count);
	for (size_t index = 0; index < count; index++) {
		if ([identifier isEqualToString:@(lists[index].provider)]) {
			return &lists[index];
		}
	}
	return NULL;
}
