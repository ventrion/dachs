package openai

import (
	"context"
	"maps"
	"slices"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

// Moderation is what OpenAI's moderation says about some content.
type Moderation struct {
	Flagged bool
	// Categories are those the content was flagged for, such as
	// "harassment/threatening".
	Categories []string
	// Scores has the confidence for each category, from 0 to 1.
	Scores map[string]float64
}

// Moderate checks whether texts and images are harmful. It is free of charge.
// To moderate the requests of a model, see Options.Moderation.
func (c Client) Moderate(ctx context.Context, content ...llm.Content) (*Moderation, error) {
	const model = "omni-moderation-latest"
	var input []any
	for _, part := range content {
		switch part := part.(type) {
		case llm.Text:
			input = append(input, textContent(string(part)))
		case *llm.File:
			if !part.IsImage() || part.ID != "" {
				return nil, llm.Unsupportedf("moderation of anything but texts and images")
			}
			url := part.URL
			if len(part.Data) > 0 {
				url = part.DataURL()
			}
			input = append(input, map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}})
		}
	}
	var out struct {
		Results []struct {
			Flagged    bool               `json:"flagged"`
			Categories map[string]bool    `json:"categories"`
			Scores     map[string]float64 `json:"category_scores"`
		} `json:"results"`
	}
	client := c.http()
	if _, err := client.JSON(ctx, httpx.Request{Path: "/moderations", Body: map[string]any{"model": model, "input": input}, Model: model}, &out); err != nil {
		return nil, err
	}
	if len(out.Results) != 1 { // there is one for all parts together
		return nil, &llm.APIError{Provider: client.Provider, Model: model, Kind: llm.ErrBadResponse, Message: "unexpected number of results"}
	}
	r := out.Results[0]
	m := &Moderation{Flagged: r.Flagged, Scores: r.Scores}
	for _, k := range slices.Sorted(maps.Keys(r.Categories)) {
		if r.Categories[k] {
			m.Categories = append(m.Categories, k)
		}
	}
	return m, nil
}
