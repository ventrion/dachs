package pricing

// unit is something that is paid for.
type unit struct {
	count string // what a provider reports: a field of llm.Usage or a key of its Details
	per   float64
	// traits narrow down what is counted. A unit includes all others that have
	// its traits and more.
	traits []string
}

// units are the keys that can occur in a price list.
var units = map[string]unit{
	"input_mtok":                      {"input_tokens", 1_000_000, []string{"tokens", "input"}},
	"output_mtok":                     {"output_tokens", 1_000_000, []string{"tokens", "output"}},
	"cache_read_mtok":                 {"cache_read_tokens", 1_000_000, []string{"tokens", "input", "cache_read"}},
	"cache_write_mtok":                {"cache_write_tokens", 1_000_000, []string{"tokens", "input", "cache_write"}},
	"cache_write_5m_mtok":             {"cache_write_5m_tokens", 1_000_000, []string{"tokens", "input", "cache_write", "5m"}},
	"cache_write_1h_mtok":             {"cache_write_1h_tokens", 1_000_000, []string{"tokens", "input", "cache_write", "1h"}},
	"input_text_mtok":                 {"input_text_tokens", 1_000_000, []string{"tokens", "input", "text"}},
	"output_text_mtok":                {"output_text_tokens", 1_000_000, []string{"tokens", "output", "text"}},
	"cache_text_read_mtok":            {"cache_text_read_tokens", 1_000_000, []string{"tokens", "input", "text", "cache_read"}},
	"cache_text_write_mtok":           {"cache_text_write_tokens", 1_000_000, []string{"tokens", "input", "text", "cache_write"}},
	"cache_text_write_5m_mtok":        {"cache_text_write_5m_tokens", 1_000_000, []string{"tokens", "input", "text", "cache_write", "5m"}},
	"cache_text_write_1h_mtok":        {"cache_text_write_1h_tokens", 1_000_000, []string{"tokens", "input", "text", "cache_write", "1h"}},
	"input_audio_mtok":                {"input_audio_tokens", 1_000_000, []string{"tokens", "input", "audio"}},
	"output_audio_mtok":               {"output_audio_tokens", 1_000_000, []string{"tokens", "output", "audio"}},
	"cache_audio_read_mtok":           {"cache_audio_read_tokens", 1_000_000, []string{"tokens", "input", "audio", "cache_read"}},
	"cache_audio_write_mtok":          {"cache_audio_write_tokens", 1_000_000, []string{"tokens", "input", "audio", "cache_write"}},
	"cache_audio_write_5m_mtok":       {"cache_audio_write_5m_tokens", 1_000_000, []string{"tokens", "input", "audio", "cache_write", "5m"}},
	"cache_audio_write_1h_mtok":       {"cache_audio_write_1h_tokens", 1_000_000, []string{"tokens", "input", "audio", "cache_write", "1h"}},
	"input_image_mtok":                {"input_image_tokens", 1_000_000, []string{"tokens", "input", "image"}},
	"output_image_mtok":               {"output_image_tokens", 1_000_000, []string{"tokens", "output", "image"}},
	"cache_image_read_mtok":           {"cache_image_read_tokens", 1_000_000, []string{"tokens", "input", "image", "cache_read"}},
	"cache_image_write_mtok":          {"cache_image_write_tokens", 1_000_000, []string{"tokens", "input", "image", "cache_write"}},
	"cache_image_write_5m_mtok":       {"cache_image_write_5m_tokens", 1_000_000, []string{"tokens", "input", "image", "cache_write", "5m"}},
	"cache_image_write_1h_mtok":       {"cache_image_write_1h_tokens", 1_000_000, []string{"tokens", "input", "image", "cache_write", "1h"}},
	"input_video_mtok":                {"input_video_tokens", 1_000_000, []string{"tokens", "input", "video"}},
	"output_video_mtok":               {"output_video_tokens", 1_000_000, []string{"tokens", "output", "video"}},
	"cache_video_read_mtok":           {"cache_video_read_tokens", 1_000_000, []string{"tokens", "input", "video", "cache_read"}},
	"cache_video_write_mtok":          {"cache_video_write_tokens", 1_000_000, []string{"tokens", "input", "video", "cache_write"}},
	"cache_video_write_5m_mtok":       {"cache_video_write_5m_tokens", 1_000_000, []string{"tokens", "input", "video", "cache_write", "5m"}},
	"cache_video_write_1h_mtok":       {"cache_video_write_1h_tokens", 1_000_000, []string{"tokens", "input", "video", "cache_write", "1h"}},
	"input_tool_mtok":                 {"input_tool_tokens", 1_000_000, []string{"tokens", "input", "tool"}},
	"input_text_tool_mtok":            {"input_text_tool_tokens", 1_000_000, []string{"tokens", "input", "text", "tool"}},
	"input_audio_tool_mtok":           {"input_audio_tool_tokens", 1_000_000, []string{"tokens", "input", "audio", "tool"}},
	"input_image_tool_mtok":           {"input_image_tool_tokens", 1_000_000, []string{"tokens", "input", "image", "tool"}},
	"input_video_tool_mtok":           {"input_video_tool_tokens", 1_000_000, []string{"tokens", "input", "video", "tool"}},
	"output_reasoning_mtok":           {"output_reasoning_tokens", 1_000_000, []string{"tokens", "output", "reasoning"}},
	"output_text_reasoning_mtok":      {"output_text_reasoning_tokens", 1_000_000, []string{"tokens", "output", "text", "reasoning"}},
	"output_audio_reasoning_mtok":     {"output_audio_reasoning_tokens", 1_000_000, []string{"tokens", "output", "audio", "reasoning"}},
	"output_image_reasoning_mtok":     {"output_image_reasoning_tokens", 1_000_000, []string{"tokens", "output", "image", "reasoning"}},
	"output_video_reasoning_mtok":     {"output_video_reasoning_tokens", 1_000_000, []string{"tokens", "output", "video", "reasoning"}},
	"output_citation_mtok":            {"output_citation_tokens", 1_000_000, []string{"tokens", "output", "citation"}},
	"output_text_citation_mtok":       {"output_text_citation_tokens", 1_000_000, []string{"tokens", "output", "text", "citation"}},
	"output_audio_citation_mtok":      {"output_audio_citation_tokens", 1_000_000, []string{"tokens", "output", "audio", "citation"}},
	"output_image_citation_mtok":      {"output_image_citation_tokens", 1_000_000, []string{"tokens", "output", "image", "citation"}},
	"output_video_citation_mtok":      {"output_video_citation_tokens", 1_000_000, []string{"tokens", "output", "video", "citation"}},
	"input_mchars":                    {"input_characters", 1_000_000, []string{"characters", "input"}},
	"input_text_messages_kcount":      {"input_text_messages", 1_000, []string{"messages", "input", "text"}},
	"audio_hours":                     {"audio_seconds", 3_600, []string{"durations", "audio"}},
	"input_audio_hours":               {"input_audio_seconds", 3_600, []string{"durations", "input", "audio"}},
	"output_audio_hours":              {"output_audio_seconds", 3_600, []string{"durations", "output", "audio"}},
	"input_gpixels":                   {"input_pixels", 1_000_000_000, []string{"pixels", "input"}},
	"input_document_kpages":           {"input_document_pages", 1_000, []string{"document_pages", "input"}},
	"input_annotated_document_kpages": {"input_annotated_document_pages", 1_000, []string{"document_pages", "input", "annotated"}},
	"rerank_searches_kcount":          {"rerank_searches", 1_000, []string{"rerank"}},
	"web_searches_kcount":             {"web_searches", 1_000, []string{"tool_calls", "web_search"}},
	"social_searches_kcount":          {"social_searches", 1_000, []string{"tool_calls", "social_search"}},
	"storage_searches_kcount":         {"storage_searches", 1_000, []string{"tool_calls", "storage_search"}},
	"code_executions_kcount":          {"code_executions", 1_000, []string{"tool_calls", "code_execution"}},
	"requests_kcount":                 {"requests", 1_000, []string{"requests"}},
}
