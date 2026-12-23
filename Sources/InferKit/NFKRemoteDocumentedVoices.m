//
//  NFKRemoteDocumentedVoices.m
//  InferKit
//

#import "NFKRemoteDocumentedVoices.h"

/*! One documented voice. languages holds the documentation's names joined by "|"; an empty gender or
	languages is one the documentation leaves out. */
typedef struct {
	const char *identifier;
	const char *name;
	const char *gender;
	const char *languages;
} NFKDocumentedVoice;

#define NFK_VOICE_COUNT(table) (sizeof(table) / sizeof((table)[0]))

#pragma mark OpenAI

// developers.openai.com/api/docs/guides/text-to-speech, read 2026-12-22. The first nine are the
// voices tts-1 and tts-1-hd speak.
static const NFKDocumentedVoice NFKOpenAIVoices[] = {
	{ "alloy", "Alloy", "", "" },
	{ "ash", "Ash", "", "" },
	{ "coral", "Coral", "", "" },
	{ "echo", "Echo", "", "" },
	{ "fable", "Fable", "", "" },
	{ "onyx", "Onyx", "", "" },
	{ "nova", "Nova", "", "" },
	{ "sage", "Sage", "", "" },
	{ "shimmer", "Shimmer", "", "" },
	{ "ballad", "Ballad", "", "" },
	{ "verse", "Verse", "", "" },
	{ "marin", "Marin", "", "" },
	{ "cedar", "Cedar", "", "" },
};
static const NSUInteger NFKOpenAITTS1VoiceCount = 9;

#pragma mark Groq

// console.groq.com/docs/text-to-speech/orpheus, read 2026-12-22.
static const NFKDocumentedVoice NFKOrpheusEnglishVoices[] = {
	{ "autumn", "Autumn", "female", "English" },
	{ "diana", "Diana", "female", "English" },
	{ "hannah", "Hannah", "female", "English" },
	{ "austin", "Austin", "male", "English" },
	{ "daniel", "Daniel", "male", "English" },
	{ "troy", "Troy", "male", "English" },
};

static const NFKDocumentedVoice NFKOrpheusSaudiVoices[] = {
	{ "abdullah", "Abdullah", "male", "Arabic (Saudi)" },
	{ "fahad", "Fahad", "male", "Arabic (Saudi)" },
	{ "sultan", "Sultan", "male", "Arabic (Saudi)" },
	{ "lulwa", "Lulwa", "female", "Arabic (Saudi)" },
	{ "noura", "Noura", "female", "Arabic (Saudi)" },
	{ "aisha", "Aisha", "female", "Arabic (Saudi)" },
};

#pragma mark Alibaba Model Studio

// alibabacloud.com/help/en/model-studio/qwen-audio-tts-voice-list, read 2026-12-22. The page serves
// the Beijing table in the Beijing region alone. It also links spreadsheets of more than 500 basic
// voices for each 3.0 model, which are absent here.
static const NFKDocumentedVoice NFKQwenAudio31PlusVoices[] = {
	{ "longanlingxin_v3.1", "Longanlingxin_v3.1", "female", "" },
	{ "xunanchuan_v3.1", "Xunanchuan", "male", "" },
	{ "longanhuan_v3.1", "Longanhuan_v3.1", "female", "" },
	{ "longanfengyue_v3.1", "Longanfengyue_v3.1", "female", "" },
};

static const NFKDocumentedVoice NFKQwenAudio31FlashVoices[] = {
	{ "longanhuan_v3.1", "Longanhuan_v3.1", "female", "Chinese (Mandarin)|English|Japanese|Korean|French|German|Portuguese|Italian|Vietnamese|Indonesian" },
	{ "longanlingxin_v3.1", "Longanlingxin_v3.1", "female", "Chinese (Mandarin)|English|Japanese|Korean|French|German|Portuguese|Italian|Vietnamese|Indonesian" },
	{ "longanfengyue_v3.1", "Longanfengyue_v3.1", "female", "Chinese (Mandarin)|English|Japanese|Korean|French|German|Portuguese|Italian|Vietnamese|Indonesian" },
	{ "xunanchuan_v3.1", "Xunanchuan", "male", "Chinese (Mandarin)|English|Japanese|Korean|French|German|Portuguese|Italian|Vietnamese|Indonesian" },
	{ "Emily_v3.1", "Emily", "female", "English" },
	{ "Luna_v3.1", "Luna", "female", "English" },
	{ "Eric_v3.1", "Eric", "male", "English" },
	{ "Luca_v3.1", "Luca", "male", "English" },
	{ "Abby_v3.1", "Abby", "female", "English" },
	{ "Annie_v3.1", "Annie", "female", "English" },
	{ "Ava_v3.1", "Ava", "female", "English" },
	{ "Beth_v3.1", "Beth", "female", "English" },
	{ "Betty_v3.1", "Betty", "female", "English" },
	{ "Cally_v3.1", "Cally", "female", "English" },
	{ "Cindy_v3.1", "Cindy", "female", "English" },
	{ "Donna_v3.1", "Donna", "female", "English" },
	{ "Andy_v3.1", "Andy", "male", "English" },
	{ "Brian_v3.1", "Brian", "male", "English" },
	{ "David_v3.1", "David", "male", "English" },
	{ "qwen-audio-3.1-tts-flash-zora_bg", "Zora", "male", "Bulgarian" },
	{ "qwen-audio-3.1-tts-flash-linde_nl", "Linde", "male", "Dutch" },
	{ "qwen-audio-3.1-tts-flash-hajnal_hu", "Hajnal", "female", "Hungarian" },
	{ "qwen-audio-3.1-tts-flash-senin_ro", "Senin", "male", "Romanian" },
	{ "qwen-audio-3.1-tts-flash-birk_da", "Birk", "male", "Danish" },
	{ "qwen-audio-3.1-tts-flash-lipa_hr", "Lipa", "male", "Croatian" },
	{ "qwen-audio-3.1-tts-flash-avgi_el", "Avgi", "male", "Greek" },
	{ "qwen-audio-3.1-tts-flash-jitrenka_cs", "Jitrenka", "male", "Czech" },
	{ "qwen-audio-3.1-tts-flash-solglimt_nn", "Solglimt", "male", "Norwegian" },
	{ "qwen-audio-3.1-tts-flash-glimma_sv", "Glimma", "female", "Swedish" },
	{ "qwen-audio-3.1-tts-flash-svar_hi", "Svar", "male", "Hindi" },
	{ "qwen-audio-3.1-tts-flash-iskra_sk", "Iskra", "female", "Slovak" },
	{ "qwen-audio-3.1-tts-flash-aava_fi", "Aava", "male", "Finnish" },
	{ "qwen-audio-3.1-tts-flash-sahar_ur", "Sahar", "male", "Urdu" },
	{ "qwen-audio-3.1-tts-flash-jasna_sr", "Jasna", "male", "Serbian" },
	{ "qwen-audio-3.1-tts-flash-brisa_es_mx", "Brisa", "female", "Mexican Spanish" },
	{ "qwen-audio-3.1-tts-flash-ausra_lt", "Ausra", "male", "Lithuanian" },
	{ "qwen-audio-3.1-tts-flash-rasa_lv", "Rasa", "female", "Latvian" },
	{ "qwen-audio-3.1-tts-flash-deniz_tr", "Deniz", "male", "Turkish" },
	{ "qwen-audio-3.1-tts-flash-ava_fa", "Ava", "male", "Persian" },
	{ "qwen-audio-3.1-tts-flash-or_he", "Or", "male", "Hebrew" },
	{ "qwen-audio-3.1-tts-flash-ayalguu_mn", "Ayalguu", "male", "Mongolian" },
	{ "qwen-audio-3.1-tts-flash-zarja_sl", "Zarja", "male", "Slovenian" },
	{ "qwen-audio-3.1-tts-flash-ishiq_az", "Ishiq", "male", "Azerbaijani" },
	{ "qwen-audio-3.1-tts-flash-zorza_pl", "Zorza", "male", "Polish" },
	{ "qwen-audio-3.1-tts-flash-alba_ca", "Alba", "male", "Catalan" },
	{ "qwen-audio-3.1-tts-flash-romduol_km", "Romduol", "male", "Khmer" },
	{ "qwen-audio-3.1-tts-flash-aurora_pt_br", "Aurora", "male", "Brazilian Portuguese" },
	{ "qwen-audio-3.1-tts-flash-dao_lo", "Dao", "male", "Lao" },
	{ "qwen-audio-3.1-tts-flash-tsiskari_ka", "Tsiskari", "male", "Georgian" },
	{ "qwen-audio-3.1-tts-flash-lente_af", "Lente", "female", "Afrikaans" },
	{ "qwen-audio-3.1-tts-flash-kiran_ne", "Kiran", "male", "Nepali" },
	{ "qwen-audio-3.1-tts-flash-zorka_be", "Zorka", "female", "Belarusian" },
	{ "qwen-audio-3.1-tts-flash-nilaav_ml", "Nilaav", "female", "Malayalam" },
	{ "qwen-audio-3.1-tts-flash-staer_lb", "Staer", "female", "Luxembourgish" },
	{ "qwen-audio-3.1-tts-flash-drita_sq", "Drita", "male", "Albanian" },
	{ "qwen-audio-3.1-tts-flash-nila_ta", "Nila", "female", "Tamil" },
	{ "qwen-audio-3.1-tts-flash-aruna_si", "Aruna", "male", "Sinhala" },
	{ "qwen-audio-3.1-tts-flash-vennela_te", "Vennela", "male", "Telugu" },
	{ "qwen-audio-3.1-tts-flash-sade_et", "Sade", "female", "Estonian" },
	{ "qwen-audio-3.1-tts-flash-bituon_ceb", "Bituon", "male", "Cebuano" },
	{ "qwen-audio-3.1-tts-flash-vedrina_bs", "Vedrina", "female", "Bosnian" },
	{ "qwen-audio-3.1-tts-flash-layaung_my", "LaYaung", "male", "Burmese" },
	{ "qwen-audio-3.1-tts-flash-luys_hy", "Luys", "female", "Armenian" },
	{ "qwen-audio-3.1-tts-flash-lumen_la", "Lumen", "male", "Latin" },
	{ "qwen-audio-3.1-tts-flash-birta_is", "Birta", "male", "Icelandic" },
	{ "qwen-audio-3.1-tts-flash-zerniq_mt", "Zerniq", "female", "Maltese" },
	{ "qwen-audio-3.1-tts-flash-nuru_sw", "Nuru", "female", "Swahili" },
	{ "qwen-audio-3.1-tts-flash-arai_kk", "Arai", "male", "Kazakh" },
	{ "qwen-audio-3.1-tts-flash-zetwal_crs", "Zetwal", "female", "Seychellois Creole" },
	{ "qwen-audio-3.1-tts-flash-zoria_uk", "Zoria", "male", "Ukrainian" },
	{ "qwen-audio-3.1-tts-flash-nagi_ja", "Nagi", "male", "Japanese" },
	{ "qwen-audio-3.1-tts-flash-haneul_ko", "Haneul", "male", "Korean" },
	{ "qwen-audio-3.1-tts-flash-aube_fr", "Aube", "female", "French" },
	{ "qwen-audio-3.1-tts-flash-lerche_de", "Lerche", "female", "German" },
	{ "qwen-audio-3.1-tts-flash-veter_ru", "Veter", "male", "Russian" },
	{ "qwen-audio-3.1-tts-flash-rugiada_it", "Rugiada", "female", "Italian" },
	{ "qwen-audio-3.1-tts-flash-albor_es", "Albor", "male", "Spanish" },
	{ "qwen-audio-3.1-tts-flash-farol_pt", "Farol", "male", "Portuguese" },
	{ "qwen-audio-3.1-tts-flash-naseem_ar", "Naseem", "male", "Arabic" },
	{ "qwen-audio-3.1-tts-flash-embun_id", "Embun", "male", "Indonesian" },
	{ "qwen-audio-3.1-tts-flash-may_vi", "May", "male", "Vietnamese" },
	{ "qwen-audio-3.1-tts-flash-bayu_ms", "Bayu", "male", "Malay" },
	{ "qwen-audio-3.1-tts-flash-sailom_th", "Sailom", "male", "Thai" },
	{ "qwen-audio-3.1-tts-flash-hiraya_tl", "Hiraya", "female", "Filipino (Tagalog)" },
};

static const NFKDocumentedVoice NFKQwenAudio31FlashBeijingVoices[] = {
	{ "yuxiaoyun_v3.1", "Yu Xiaoyun", "female", "Chinese (Mandarin)" },
	{ "qiaoxiaojiao_v3.1", "Qiao Xiaojiao", "female", "Chinese (Mandarin)" },
	{ "xiaxiaochen_v3.1", "Xia Xiaochen", "female", "Chinese (Mandarin)" },
	{ "anmingyuan_v3.1", "An Mingyuan", "male", "Chinese (Mandarin)" },
	{ "wenhuaiqing_v3.1", "Wen Huaiqing", "female", "Chinese (Mandarin)" },
	{ "anxiaolan_v3.1", "An Xiaolan", "female", "Chinese (Mandarin)" },
	{ "xieshurou_v3.1", "Xie Shurou", "female", "Chinese (Mandarin)" },
	{ "baiqinglan_v3.1", "Bai Qinglan", "female", "Chinese (Mandarin)" },
	{ "xuyuyuan_v3.1", "Xu Yuyuan", "female", "Chinese (Mandarin)" },
	{ "anruorou_v3.1", "An Ruorou", "female", "Chinese (Mandarin)" },
	{ "wenhuaizhi_v3.1", "Wen Huaizhi", "female", "Chinese (Mandarin)" },
	{ "xiaoxingzhi_v3.1", "Xiao Xingzhi", "female", "Chinese (Mandarin)" },
	{ "guyunshu_v3.1", "Gu Yunshu", "female", "Chinese (Mandarin)" },
	{ "huozhuoshi_v3.1", "Huo Zhuoshi", "male", "Chinese (Mandarin)" },
	{ "yeqinghe_v3.1", "Ye Qinghe", "female", "Chinese (Mandarin)" },
	{ "yunhuanhuan_v3.1", "Yun Huanhuan", "female", "Chinese (Mandarin)" },
	{ "xuxiaoqiao_v3.1", "Xu Xiaoqiao", "female", "Chinese (Mandarin)" },
	{ "baianran_v3.1", "Bai Anran", "female", "Chinese (Mandarin)" },
	{ "xuyanchu_v3.1", "Xu Yanchu", "female", "Chinese (Mandarin)" },
	{ "yezhiqing_v3.1", "Ye Zhiqing", "female", "Chinese (Mandarin)" },
	{ "andi_v3.1", "Andi", "male", "Chinese (Mandarin)" },
	{ "anyuqing_v3.1", "Anyuqing", "female", "Chinese (Mandarin)" },
	{ "linxiaoling_v3.1", "Linxiaoling", "female", "Chinese (Mandarin)" },
	{ "longfeifei_v3.1", "Longfeifei_v3.1", "female", "Chinese (Mandarin)" },
	{ "longjing_v3.1", "Longjing_v3.1", "female", "Chinese (Mandarin)" },
	{ "longqiang_v3.1", "Longqiang_v3.1", "female", "Chinese (Mandarin)" },
	{ "longyan_v3.1", "Longyan_v3.1", "female", "Chinese (Mandarin)" },
	{ "longxiaobai_v3.1", "Longxiaobai_v3.1", "female", "Chinese (Mandarin)" },
	{ "longyue_v3.1", "Longyue_v3.1", "female", "Chinese (Mandarin)" },
	{ "longcheng_v3.1", "Longcheng_v3.1", "male", "Chinese (Mandarin)" },
	{ "longlaotie_v3.1", "Longlaotie_v3.1", "male", "Chinese (Mandarin)" },
	{ "longshao_v3.1", "Longshao_v3.1", "male", "Chinese (Mandarin)" },
	{ "longshu_v3.1", "Longshu_v3.1", "male", "Chinese (Mandarin)" },
	{ "longze_v3.1", "Longze_v3.1", "male", "Chinese (Mandarin)" },
	{ "longhao_v3.1", "Longhao_v3.1", "male", "Chinese (Mandarin)" },
	{ "longjin_v3.1", "Longjin_v3.1", "male", "Chinese (Mandarin)" },
	{ "longnan_v3.1", "Longnan_v3.1", "male", "Chinese (Mandarin)" },
	{ "longshuo_v3.1", "Longshuo_v3.1", "male", "Chinese (Mandarin)" },
	{ "longtian_v3.1", "Longtian_v3.1", "male", "Chinese (Mandarin)" },
	{ "longxiaocheng_v3.1", "Longxiaocheng_v3.1", "male", "Chinese (Mandarin)" },
	{ "longke_v3.1", "Longke_v3.1", "", "Chinese (Mandarin)" },
	{ "loongbella_v3.1", "Bella_v3.1", "female", "Chinese (Mandarin)|English" },
	{ "longanyuanfei_v3.1", "Longanyuanfei_v3.1", "female", "" },
	{ "longjielidou_v3.1", "Longjielidou_v3.1", "male", "" },
	{ "longanlingxi_v3.1", "Longanlingxi_v3.1", "female", "" },
	{ "longhuohuo_v3.1", "Longhuohuo_v3.1", "male", "" },
	{ "longyingtao_v3.1", "Longyingtao_v3.1", "female", "" },
	{ "longanya_v3.1", "Longanya_v3.1", "female", "" },
	{ "longwan_v3.1", "Longwan_v3.1", "female", "" },
	{ "longxing_v3.1", "Longxing_v3.1", "female", "" },
	{ "longhua_v3.1", "Longhua_v3.1", "female", "" },
	{ "longhan_v3.1", "Longhan_v3.1", "male", "" },
	{ "longanzhi_v3.1", "Longanzhi_v3.1", "male", "" },
	{ "longzhe_v3.1", "Longzhe_v3.1", "male", "" },
	{ "longanyang_v3.1", "Longanyang_v3.1", "male", "" },
	{ "libai_v3.1", "Li Bai_v3.1", "male", "" },
	{ "longling_v3.1", "Longling_v3.1", "female", "" },
	{ "longniuniu_v3.1", "Longniuniu_v3.1", "male", "" },
	{ "longshanshan_v3.1", "Longshanshan_v3.1", "male", "" },
	{ "longpaopao_v3.1", "Longpaopao_v3.1", "female", "" },
	{ "loongstella_v3.1", "loongstella_v3.1", "female", "" },
	{ "longyuan_v3.1", "Longyuan_v3.1", "female", "" },
	{ "longmiao_v3.1", "Longmiao_v3.1", "female", "" },
	{ "longsanshu_v3.1", "Longsanshu_v3.1", "male", "" },
	{ "longanli_v3.1", "Longanli_v3.1", "female", "" },
	{ "longanwen_v3.1", "Longanwen_v3.1", "female", "" },
	{ "longanlang_v3.1", "Longanlang_v3.1", "male", "" },
	{ "longxiaoxia_v3.1", "Longxiaoxia_v3.1", "female", "" },
	{ "longanchong_v3.1", "Longanchong_v3.1", "male", "" },
};

static const NFKDocumentedVoice NFKQwenAudio30PlusVoices[] = {
	{ "longanlingxin", "Longan Lingxin", "female", "Chinese (Mandarin)|English" },
	{ "longanlufeng", "Longan Lufeng", "male", "Chinese (Mandarin)|English" },
};

static const NFKDocumentedVoice NFKQwenAudio30FlashVoices[] = {
	{ "longanfengyue", "Longan Fengyue", "female", "Chinese (Mandarin)|English" },
	{ "longanyuanfei", "Longan Yuanfei", "female", "Chinese (Mandarin)|English" },
	{ "longanlingxi", "Longan Lingxi", "female", "Chinese (Mandarin)|English" },
	{ "longanxiaoxin", "Longan Xiaoxin", "female", "Chinese (Mandarin)|English" },
	{ "longanhuan_v3.6", "Longanhuan", "female", "Chinese (Mandarin)|English" },
	{ "longjielidou_v3.6", "Longjielidou", "male", "Chinese (Mandarin)|English" },
	{ "longpaopao_v3.6", "Longpaopao", "female", "Chinese (Mandarin)|English" },
	{ "longhuohuo_v3.6", "Longhuohuo", "male", "Chinese (Mandarin)|English" },
	{ "longchuanshu_v3.6", "Longchuanshu", "male", "Chinese (Mandarin)|English" },
	{ "loongmary", "loongmary", "female", "English" },
	{ "loongeva_v3.6", "loongeva", "female", "English" },
	{ "loongjohn", "loongJohn", "male", "English" },
};

#pragma mark Lookup

static void NFKAppendVoices(NSMutableArray<NFKRemoteVoice *> *voices, const NFKDocumentedVoice *table, NSUInteger count)
{
	for (NSUInteger i = 0; i < count; i++) {
		NSString *identifier = @(table[i].identifier);
		NSString *name = @(table[i].name);
		NSString *languageList = @(table[i].languages);
		NSArray<NSString *> *languages = languageList.length > 0 ? [languageList componentsSeparatedByString:@"|"] : @[];
		NSMutableDictionary *raw = [@{ @"voice": identifier, @"name": name, @"languages": languages } mutableCopy];
		if (table[i].gender[0] != '\0') {
			raw[@"gender"] = @(table[i].gender);
		}
		[voices addObject:[[NFKRemoteVoice alloc] initWithIdentifier:identifier name:name languages:languages raw:raw]];
	}
}

static BOOL NFKHostIsWithin(NSURL *url, NSString *domain)
{
	NSString *host = url.host.lowercaseString;
	return [host isEqualToString:domain] || [host hasSuffix:[@"." stringByAppendingString:domain]];
}

/*! Whether a Model Studio endpoint is in the Beijing region: its DashScope host, or a workspace host
	that names the region. */
static BOOL NFKModelStudioIsBeijing(NSURL *endpointURL)
{
	NSString *host = endpointURL.host.lowercaseString;
	return [host isEqualToString:@"dashscope.aliyuncs.com"] || [host containsString:@".cn-beijing."];
}

static void NFKAppendModelStudioVoices(NSMutableArray<NFKRemoteVoice *> *voices, NSString *model, NSURL *endpointURL)
{
	if ([model hasPrefix:@"qwen-audio-3.1-tts-plus"]) {
		NFKAppendVoices(voices, NFKQwenAudio31PlusVoices, NFK_VOICE_COUNT(NFKQwenAudio31PlusVoices));
	} else if ([model hasPrefix:@"qwen-audio-3.1-tts-flash"]) {
		NFKAppendVoices(voices, NFKQwenAudio31FlashVoices, NFK_VOICE_COUNT(NFKQwenAudio31FlashVoices));
		if (NFKModelStudioIsBeijing(endpointURL)) {
			NFKAppendVoices(voices, NFKQwenAudio31FlashBeijingVoices, NFK_VOICE_COUNT(NFKQwenAudio31FlashBeijingVoices));
		}
	} else if ([model hasPrefix:@"qwen-audio-3.0-tts-plus"]) {
		NFKAppendVoices(voices, NFKQwenAudio30PlusVoices, NFK_VOICE_COUNT(NFKQwenAudio30PlusVoices));
	} else if ([model hasPrefix:@"qwen-audio-3.0-tts-flash"]) {
		NFKAppendVoices(voices, NFKQwenAudio30FlashVoices, NFK_VOICE_COUNT(NFKQwenAudio30FlashVoices));
	}
}

NSArray<NFKRemoteVoice *> *NFKRemoteDocumentedVoices(NFKRemoteSpeechAPIStyle style, NSURL *endpointURL, NSString *modelName)
{
	NSString *model = modelName.lowercaseString;
	if (model.length == 0) {
		return nil;
	}
	NSMutableArray<NFKRemoteVoice *> *voices = [NSMutableArray array];
	if (style == NFKRemoteSpeechAPIStyleModelStudio) {
		NFKAppendModelStudioVoices(voices, model, endpointURL);
	} else if (style == NFKRemoteSpeechAPIStyleOpenAI && NFKHostIsWithin(endpointURL, @"openai.com")) {
		if ([model hasPrefix:@"gpt-4o-mini-tts"]) {
			NFKAppendVoices(voices, NFKOpenAIVoices, NFK_VOICE_COUNT(NFKOpenAIVoices));
		} else if ([model hasPrefix:@"tts-1"]) {
			NFKAppendVoices(voices, NFKOpenAIVoices, NFKOpenAITTS1VoiceCount);
		}
	} else if (style == NFKRemoteSpeechAPIStyleOpenAI && NFKHostIsWithin(endpointURL, @"groq.com")) {
		if ([model hasSuffix:@"orpheus-v1-english"]) {
			NFKAppendVoices(voices, NFKOrpheusEnglishVoices, NFK_VOICE_COUNT(NFKOrpheusEnglishVoices));
		} else if ([model hasSuffix:@"orpheus-arabic-saudi"]) {
			NFKAppendVoices(voices, NFKOrpheusSaudiVoices, NFK_VOICE_COUNT(NFKOrpheusSaudiVoices));
		}
	}
	return voices.count > 0 ? voices : nil;
}
