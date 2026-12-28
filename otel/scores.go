package otel

import (
	"context"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/log"
	semconv "go.opentelemetry.io/otel/semconv/v1.45.0"

	"github.com/ventrion/dachs/evals"
)

// Scores returns a function that records the findings of evaluators as events
// named gen_ai.evaluation.result, for example those of a monitor:
//
//	m := &evals.Monitor{Evaluators: …, Report: otel.Scores(cfg)}
//	a, err := agent.New[string](model, otel.Trace(cfg), m.Agent())
//
// With the options in this order the events belong to the span of the run that
// was judged. A check has the label "pass" or "fail" and the value 1 or 0. An
// evaluator that did not work has an error.type.
func Scores(c Config) func(ctx context.Context, t *evals.Trial) {
	loggers := c.Loggers
	if loggers == nil {
		loggers = otel.GetLoggerProvider()
	}
	logger := loggers.Logger(scope, log.WithSchemaURL(semconv.SchemaURL))
	return func(ctx context.Context, t *evals.Trial) {
		emit := func(name string, attrs ...attribute.KeyValue) {
			var r log.Record
			r.SetEventName("gen_ai.evaluation.result")
			r.SetTimestamp(time.Now())
			r.SetSeverity(log.SeverityInfo)
			r.AddAttributes(attribute.String("gen_ai.evaluation.name", name))
			r.AddAttributes(attrs...)
			if c.Attributes != nil {
				r.AddAttributes(c.Attributes(ctx)...)
			}
			logger.Emit(ctx, r)
		}
		for _, s := range t.Scores {
			var attrs []attribute.KeyValue
			switch v := s.Value.(type) {
			case bool:
				label, value := "fail", 0.0
				if v {
					label, value = "pass", 1
				}
				attrs = append(attrs, attribute.String("gen_ai.evaluation.score.label", label), attribute.Float64("gen_ai.evaluation.score.value", value))
			case float64:
				attrs = append(attrs, attribute.Float64("gen_ai.evaluation.score.value", v))
			case string:
				attrs = append(attrs, attribute.String("gen_ai.evaluation.score.label", v))
			}
			if s.Reason != "" && !c.NoContent {
				attrs = append(attrs, attribute.String("gen_ai.evaluation.explanation", c.text(s.Reason)))
			}
			emit(s.Name, attrs...)
		}
		for _, f := range t.Failures {
			attrs := []attribute.KeyValue{semconv.ErrorTypeOther}
			if !c.NoContent {
				attrs = append(attrs, semconv.ExceptionMessage(c.text(f.Error)))
			}
			emit(f.Name, attrs...)
		}
	}
}
