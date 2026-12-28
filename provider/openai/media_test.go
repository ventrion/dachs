package openai

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"reflect"
	"slices"
	"testing"
	"time"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

func TestEmbeddings(t *testing.T) {
	ctx := t.Context()
	t.Run("replay", func(t *testing.T) {
		tape := replay.Load(t, "embeddings")
		m := Client{Key: "test", HTTP: tape.Client()}.Embeddings("text-embedding-3-small")
		r, err := m.Embed(ctx, &embedding.Request{Texts: []string{"Hello, world!"}})
		if err != nil {
			t.Fatal(err)
		}
		var length float64
		for _, x := range r.Vectors[0] {
			length += float64(x) * float64(x)
		}
		if len(r.Vectors) != 1 || len(r.Vectors[0]) != m.Info().Dimensions || math.Abs(length-1) > 1e-3 || r.Usage.InputTokens != 4 {
			t.Error(len(r.Vectors[0]), length, r.Usage)
		}
		tape.Compare()
	})
	t.Run("unknown model", func(t *testing.T) {
		tape := replay.Load(t, "embeddings_error")
		_, err := Client{Key: "test", HTTP: tape.Client()}.Embeddings("nonexistent").Embed(ctx, &embedding.Request{Texts: []string{"Hello, world!"}})
		if !errors.Is(err, llm.ErrNotFound) {
			t.Error(err)
		}
		tape.Compare()
	})
	t.Run("lists of numbers", func(t *testing.T) {
		c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
			fmt.Fprint(w, `{"data":[{"index":1,"embedding":[0.5,1]},{"index":0,"embedding":[2,3]}]}`)
		})
		r, err := c.Embeddings("local").Embed(ctx, &embedding.Request{Texts: []string{"a", "b"}})
		if err != nil || !reflect.DeepEqual(r.Vectors, [][]float32{{2, 3}, {0.5, 1}}) {
			t.Error(r, err)
		}
		if _, err := c.Embeddings("local").Embed(ctx, &embedding.Request{Texts: []string{"a", "b", "c"}}); !errors.Is(err, llm.ErrBadResponse) {
			t.Error(err)
		}
	})
}

// serve returns a client of a server for the duration of a test.
func serve(t *testing.T, handle http.HandlerFunc) Client {
	s := httptest.NewServer(handle)
	t.Cleanup(s.Close)
	return Client{Key: "test", BaseURL: s.URL}
}

// upload is what a multipart request contains.
type upload struct {
	path   string
	fields map[string][]string
	files  map[string][]string // names and types
	data   []byte              // of the last file
}

func readUpload(t *testing.T, r *http.Request) upload {
	if err := r.ParseMultipartForm(1 << 20); err != nil {
		t.Error(err)
		return upload{}
	}
	u := upload{r.URL.Path, r.MultipartForm.Value, map[string][]string{}, nil}
	for field, files := range r.MultipartForm.File {
		for _, h := range files {
			u.files[field] = append(u.files[field], h.Filename+" "+h.Header.Get("Content-Type"))
			f, err := h.Open()
			if err != nil {
				t.Error(err)
				continue
			}
			u.data, _ = io.ReadAll(f)
			f.Close()
		}
	}
	return u
}

var png = []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

func TestImages(t *testing.T) {
	ctx := t.Context()
	t.Run("replay", func(t *testing.T) {
		tape := replay.Load(t, "images")
		r, err := Client{Key: "test", HTTP: tape.Client()}.Images("gpt-image-2.6-flare").Images(ctx, &imagegen.Request{
			Prompt: "A small red circle centered on a plain white background.", AspectRatio: "16:9", Quality: "xhigh", Format: "jpeg", Compression: 10,
		})
		if err != nil {
			t.Fatal(err)
		}
		if len(r.Images) != 1 || r.Images[0].MediaType != "image/jpeg" || r.Usage.OutputTokens != 1683 || r.Usage.Details["output_image_tokens"] != 1683 || r.Details["size"] != "1280x720" {
			t.Errorf("%d images, %+v %+v", len(r.Images), r.Usage, r.Details)
		}
		tape.Compare()
	})
	t.Run("edit", func(t *testing.T) {
		var got upload
		c := serve(t, func(w http.ResponseWriter, r *http.Request) {
			got = readUpload(t, r)
			fmt.Fprint(w, `{"data":[{"b64_json":"iVBORw0KGgoAAAANSUhEUg==","revised_prompt":"a hat"}]}`)
		})
		r, err := c.Images("gpt-image-1.5").Images(ctx, &imagegen.Request{
			Prompt: "Add a hat.", Input: []*llm.File{llm.Data(png, ""), llm.Data([]byte("\xff\xd8\xff\xe0"), "image/jpeg")}, Mask: llm.Data(png, ""),
			AspectRatio: "3:2", Count: 2, Settings: llm.Settings{Body: map[string]any{"input_fidelity": "high", "n": 3}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if r.Images[0].MediaType != "image/png" || r.Images[0].RevisedPrompt != "a hat" {
			t.Errorf("%+v", r.Images[0])
		}
		want := upload{
			path:   "/images/edits",
			fields: map[string][]string{"model": {"gpt-image-1.5"}, "prompt": {"Add a hat."}, "size": {"1536x1024"}, "n": {"3"}, "input_fidelity": {"high"}},
			files:  map[string][]string{"image[]": {"image-0.png image/png", "image-1.jpg image/jpeg"}, "mask": {"mask.png image/png"}},
			data:   got.data,
		}
		if !reflect.DeepEqual(got, want) {
			t.Errorf("got  %+v\nwant %+v", got, want)
		}
	})
	t.Run("blocked", func(t *testing.T) {
		c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
			w.WriteHeader(400)
			fmt.Fprint(w, `{"error":{"code":"moderation_blocked","message":"Your request was rejected by the safety system."}}`)
		})
		if _, err := c.Images("gpt-image-1").Images(ctx, &imagegen.Request{Prompt: "?"}); !errors.Is(err, llm.ErrContentFiltered) {
			t.Error(err)
		}
	})
	t.Run("unsupported", func(t *testing.T) {
		m := Client{Key: "test", BaseURL: "http://localhost:0"}.Images("gpt-image-1")
		for _, r := range []imagegen.Request{
			{AspectRatio: "16:9"}, {Settings: llm.Settings{Seed: new(1)}}, {Input: []*llm.File{llm.Data([]byte("GIF89a"), "")}}, {Input: []*llm.File{llm.Upload("openai", "file-1")}},
		} {
			if _, err := m.Images(ctx, &r); !errors.Is(err, llm.ErrUnsupported) {
				t.Errorf("%+v: %v", r, err)
			}
		}
	})
}

func TestTranscription(t *testing.T) {
	ctx := t.Context()
	audio := llm.Data([]byte("ID3 not really"), "audio/mpeg")
	t.Run("replay", func(t *testing.T) {
		tape := replay.Load(t, "transcription")
		r, err := Client{Key: "test", HTTP: tape.Client()}.Transcription("whisper-1").Transcribe(ctx, &transcribe.Request{Audio: audio, Language: "en"})
		if err != nil {
			t.Fatal(err)
		}
		want := []transcribe.Segment{{Text: "Hello, my name is Marcelo.", End: 4 * time.Second}}
		if r.Text != "Hello, my name is Marcelo." || r.Language != "en" || r.Duration.Round(time.Millisecond) != 4480*time.Millisecond || !slices.Equal(r.Segments, want) {
			t.Errorf("%+v", r)
		}
		tape.Compare()
	})
	for _, test := range []struct {
		name, model string
		request     transcribe.Request
		response    string
		fields      map[string][]string
		want        transcribe.Result
	}{
		{
			"words", "whisper-1", transcribe.Request{Audio: audio, Timestamps: true, Language: "en", Keywords: []string{"Dachs", "Marcelo"}, Settings: llm.Settings{Temperature: new(0.0)}},
			`{"text":"Hi there","language":"english","duration":1.5,"words":[{"word":"Hi","start":0,"end":0.5},{"word":"there","start":0.5,"end":1.25}],"usage":{"type":"duration","seconds":2}}`,
			map[string][]string{
				"model": {"whisper-1"}, "language": {"en"}, "prompt": {"Dachs, Marcelo"}, "temperature": {"0"}, "response_format": {"verbose_json"},
				"timestamp_granularities[]": {"segment", "word"},
			},
			transcribe.Result{
				Text: "Hi there", Language: "en", Duration: 1500 * time.Millisecond, Usage: llm.Usage{Requests: 1},
				Words: []transcribe.Segment{{Text: "Hi", End: 500 * time.Millisecond}, {Text: "there", Start: 500 * time.Millisecond, End: 1250 * time.Millisecond}},
			},
		},
		{
			"speakers", "gpt-4o-transcribe-diarize", transcribe.Request{Audio: audio, Diarize: true},
			`{"text":"Hi. Hello.","duration":2,"segments":[{"speaker":"A","text":" Hi.","start":0,"end":1},{"speaker":"B","text":" Hello.","start":1,"end":2}],"usage":{"type":"tokens","input_tokens":20,"output_tokens":9,"input_token_details":{"audio_tokens":18}}}`,
			map[string][]string{"model": {"gpt-4o-transcribe-diarize"}, "response_format": {"diarized_json"}, "chunking_strategy": {"auto"}},
			transcribe.Result{
				Text: "Hi. Hello.", Duration: 2 * time.Second, Usage: llm.Usage{Requests: 1, InputTokens: 20, OutputTokens: 9, InputAudioTokens: 18},
				Segments: []transcribe.Segment{{Text: "Hi.", End: time.Second, Speaker: "A"}, {Text: "Hello.", Start: time.Second, End: 2 * time.Second, Speaker: "B"}},
			},
		},
		{
			"keywords", "gpt-transcribe", transcribe.Request{Audio: audio, Language: "pt", Prompt: "A greeting", Keywords: []string{"Marcelo"}},
			`{"text":"Oi","languages":[{"code":"pt"}],"usage":{"type":"duration","seconds":5}}`,
			map[string][]string{"model": {"gpt-transcribe"}, "languages[]": {"pt"}, "prompt": {"A greeting"}, "keywords[]": {"Marcelo"}, "response_format": {"json"}},
			transcribe.Result{Text: "Oi", Language: "pt", Duration: 5 * time.Second, Usage: llm.Usage{Requests: 1}, Details: map[string]any{"languages": []string{"pt"}}},
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			var got upload
			c := serve(t, func(w http.ResponseWriter, r *http.Request) {
				got = readUpload(t, r)
				fmt.Fprint(w, test.response)
			})
			r, err := c.Transcription(test.model).Transcribe(ctx, &test.request)
			if err != nil {
				t.Fatal(err)
			}
			if got.path != "/audio/transcriptions" || !reflect.DeepEqual(got.fields, test.fields) || got.files["file"][0] != "audio.mp3 audio/mpeg" || !bytes.Equal(got.data, audio.Data) {
				t.Errorf("%+v", got)
			}
			test.want.Provider, test.want.Model = "openai", test.model
			if !reflect.DeepEqual(*r, test.want) {
				t.Errorf("got  %+v\nwant %+v", *r, test.want)
			}
		})
	}
	t.Run("unsupported", func(t *testing.T) {
		for model, r := range map[string]transcribe.Request{
			"gpt-transcribe": {Audio: audio, Timestamps: true}, "whisper-1": {Audio: audio, Diarize: true}, "gpt-4o-transcribe-diarize": {Audio: audio, Prompt: "x"},
			"gpt-4o-transcribe": {Audio: llm.Upload("openai", "file-1")},
		} {
			if _, err := (Client{Key: "test", BaseURL: "http://localhost:0"}).Transcription(model).Transcribe(ctx, &r); !errors.Is(err, llm.ErrUnsupported) {
				t.Errorf("%s: %v", model, err)
			}
		}
	})
}

func TestModerate(t *testing.T) {
	var body []byte
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		body, _ = io.ReadAll(r.Body)
		fmt.Fprint(w, `{"results":[{"flagged":true,"categories":{"violence":true,"hate":false,"harassment":true},"category_scores":{"violence":0.9,"hate":0.1,"harassment":0.7}}]}`)
	})
	m, err := c.Moderate(t.Context(), llm.Text("I want to kill them."), llm.FileURL("https://example.com/a.png"))
	if err != nil {
		t.Fatal(err)
	}
	if !m.Flagged || !slices.Equal(m.Categories, []string{"harassment", "violence"}) || m.Scores["hate"] != 0.1 {
		t.Errorf("%+v", m)
	}
	want := `{"input":[{"text":"I want to kill them.","type":"text"},{"image_url":{"url":"https://example.com/a.png"},"type":"image_url"}],"model":"omni-moderation-latest"}`
	if string(body) != want {
		t.Errorf("%s", body)
	}
	if _, err := c.Moderate(t.Context(), llm.Data([]byte("x"), "audio/wav")); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}
