package temporal_test

import (
	"context"
	"fmt"
	"net"
	"slices"
	"strconv"
	"sync"
	"testing"
	"time"

	commandpb "go.temporal.io/api/command/v1"
	commonpb "go.temporal.io/api/common/v1"
	enumspb "go.temporal.io/api/enums/v1"
	failurepb "go.temporal.io/api/failure/v1"
	historypb "go.temporal.io/api/history/v1"
	namespacepb "go.temporal.io/api/namespace/v1"
	taskqueuepb "go.temporal.io/api/taskqueue/v1"
	"go.temporal.io/api/workflowservice/v1"
	"go.temporal.io/sdk/client"
	"go.temporal.io/sdk/log"
	"go.temporal.io/sdk/worker"
	"google.golang.org/grpc"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/credentials/insecure"
	"google.golang.org/grpc/status"
	"google.golang.org/protobuf/types/known/timestamppb"
)

func init() {
	// Workers forget a workflow after each of its tasks and have to replay it
	// from the history, as after a crash.
	worker.SetStickyWorkflowCacheSize(0)
}

// server does what the Temporal server does for a single workflow execution, as
// far as the tests need it. Unlike the test suite of the SDK it keeps a history,
// so that workers can really replay it, and can lose their answers.
type server struct {
	workflowservice.UnimplementedWorkflowServiceServer
	mu       sync.Mutex
	changed  chan struct{} // closed and replaced on each change
	history  []*historypb.HistoryEvent
	buffered []*historypb.HistoryEvent // what happened during a workflow task
	task     enumspb.EventType         // the state of the workflow task, 0 if there is none
	previous int64                     // the last workflow task that was completed
	attempts map[int64]*attempt        // unfinished activities by the event that scheduled them
	closed   bool
	broken   string // why a workflow task failed

	answers int  // from workers so far
	lose    int  // the number of the answer that does not arrive
	keep    bool // it arrives, but the worker does not learn that
}

type attempt struct {
	*historypb.ActivityTaskScheduledEventAttributes
	number  int32
	running bool
	cancel  bool
	details *commonpb.Payloads
}

// start serves s and returns a client for it.
func (s *server) start(t *testing.T) client.Client {
	t.Helper()
	s.changed, s.attempts = make(chan struct{}), map[int64]*attempt{}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	g := grpc.NewServer()
	workflowservice.RegisterWorkflowServiceServer(g, s)
	go func() { _ = g.Serve(l) }()
	t.Cleanup(g.Stop)
	c, err := client.Dial(client.Options{HostPort: l.Addr().String(), Logger: quiet{}, ConnectionOptions: client.ConnectionOptions{
		DialOptions: []grpc.DialOption{grpc.WithTransportCredentials(insecure.NewCredentials())},
	}})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

type quiet struct{}

func (quiet) Debug(string, ...any) {}
func (quiet) Info(string, ...any)  {}
func (quiet) Warn(string, ...any)  {}
func (quiet) Error(string, ...any) {}

var _ log.Logger = quiet{}

// update changes the state.
func (s *server) update(fn func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	fn()
	close(s.changed)
	s.changed = make(chan struct{})
}

// wait blocks until fn, which may change the state, returns true.
func (s *server) wait(ctx context.Context, fn func() bool) bool {
	for {
		s.mu.Lock()
		ok, changed := fn(), s.changed
		s.mu.Unlock()
		if ok {
			return true
		}
		select {
		case <-changed:
		case <-ctx.Done():
			return false
		}
	}
}

func (s *server) append(events ...*historypb.HistoryEvent) int64 {
	for _, e := range events {
		e.EventId, e.EventTime = int64(len(s.history)+1), timestamppb.Now()
		s.history = append(s.history, e)
	}
	return int64(len(s.history))
}

// happen adds events that the workflow has to be told about.
func (s *server) happen(events ...*historypb.HistoryEvent) {
	if s.closed {
		return
	}
	if s.task == enumspb.EVENT_TYPE_WORKFLOW_TASK_STARTED {
		s.buffered = append(s.buffered, events...)
		return
	}
	s.append(events...)
	if s.task == 0 {
		s.schedule()
	}
}

func (s *server) schedule() {
	s.task = enumspb.EVENT_TYPE_WORKFLOW_TASK_SCHEDULED
	s.append(&historypb.HistoryEvent{EventType: s.task, Attributes: &historypb.HistoryEvent_WorkflowTaskScheduledEventAttributes{
		WorkflowTaskScheduledEventAttributes: &historypb.WorkflowTaskScheduledEventAttributes{TaskQueue: &taskqueuepb.TaskQueue{Name: "q"}, Attempt: 1},
	}})
}

// lost counts an answer. It reports whether the answer has to be ignored, and
// what to say to the worker.
func (s *server) lost() (ignore bool, err error) {
	s.answers++
	if s.answers == s.lose {
		return !s.keep, status.Error(codes.InvalidArgument, "crash")
	}
	return false, nil
}

func (s *server) GetSystemInfo(context.Context, *workflowservice.GetSystemInfoRequest) (*workflowservice.GetSystemInfoResponse, error) {
	return &workflowservice.GetSystemInfoResponse{Capabilities: &workflowservice.GetSystemInfoResponse_Capabilities{}}, nil
}

func (s *server) DescribeNamespace(context.Context, *workflowservice.DescribeNamespaceRequest) (*workflowservice.DescribeNamespaceResponse, error) {
	return &workflowservice.DescribeNamespaceResponse{NamespaceInfo: &namespacepb.NamespaceInfo{Name: "default"}}, nil
}

func (s *server) StartWorkflowExecution(_ context.Context, r *workflowservice.StartWorkflowExecutionRequest) (*workflowservice.StartWorkflowExecutionResponse, error) {
	s.update(func() {
		s.happen(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_EXECUTION_STARTED, Attributes: &historypb.HistoryEvent_WorkflowExecutionStartedEventAttributes{
			WorkflowExecutionStartedEventAttributes: &historypb.WorkflowExecutionStartedEventAttributes{
				WorkflowType: r.WorkflowType, TaskQueue: r.TaskQueue, Input: r.Input, WorkflowTaskTimeout: r.WorkflowTaskTimeout,
				OriginalExecutionRunId: "run", FirstExecutionRunId: "run", Attempt: 1,
			},
		}})
	})
	return &workflowservice.StartWorkflowExecutionResponse{RunId: "run", Started: true}, nil
}

func (s *server) SignalWorkflowExecution(_ context.Context, r *workflowservice.SignalWorkflowExecutionRequest) (*workflowservice.SignalWorkflowExecutionResponse, error) {
	s.update(func() {
		s.happen(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_EXECUTION_SIGNALED, Attributes: &historypb.HistoryEvent_WorkflowExecutionSignaledEventAttributes{
			WorkflowExecutionSignaledEventAttributes: &historypb.WorkflowExecutionSignaledEventAttributes{SignalName: r.SignalName, Input: r.Input},
		}})
	})
	return &workflowservice.SignalWorkflowExecutionResponse{}, nil
}

func (s *server) RequestCancelWorkflowExecution(context.Context, *workflowservice.RequestCancelWorkflowExecutionRequest) (*workflowservice.RequestCancelWorkflowExecutionResponse, error) {
	s.update(func() {
		s.happen(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_EXECUTION_CANCEL_REQUESTED, Attributes: &historypb.HistoryEvent_WorkflowExecutionCancelRequestedEventAttributes{
			WorkflowExecutionCancelRequestedEventAttributes: &historypb.WorkflowExecutionCancelRequestedEventAttributes{},
		}})
	})
	return &workflowservice.RequestCancelWorkflowExecutionResponse{}, nil
}

// GetWorkflowExecutionHistory is what a client waits for the result with.
func (s *server) GetWorkflowExecutionHistory(ctx context.Context, _ *workflowservice.GetWorkflowExecutionHistoryRequest) (*workflowservice.GetWorkflowExecutionHistoryResponse, error) {
	if !s.wait(ctx, func() bool { return s.closed }) {
		return nil, status.FromContextError(ctx.Err()).Err()
	}
	return &workflowservice.GetWorkflowExecutionHistoryResponse{History: &historypb.History{Events: s.history[len(s.history)-1:]}}, nil
}

func (s *server) PollWorkflowTaskQueue(ctx context.Context, _ *workflowservice.PollWorkflowTaskQueueRequest) (r *workflowservice.PollWorkflowTaskQueueResponse, _ error) {
	s.wait(ctx, func() bool {
		if s.task != enumspb.EVENT_TYPE_WORKFLOW_TASK_SCHEDULED {
			return false
		}
		s.task = enumspb.EVENT_TYPE_WORKFLOW_TASK_STARTED
		id := s.append(&historypb.HistoryEvent{EventType: s.task, Attributes: &historypb.HistoryEvent_WorkflowTaskStartedEventAttributes{
			WorkflowTaskStartedEventAttributes: &historypb.WorkflowTaskStartedEventAttributes{ScheduledEventId: int64(len(s.history))},
		}})
		r = &workflowservice.PollWorkflowTaskQueueResponse{
			TaskToken: []byte("workflow"), WorkflowExecution: &commonpb.WorkflowExecution{WorkflowId: "id", RunId: "run"},
			WorkflowType:   s.history[0].GetWorkflowExecutionStartedEventAttributes().WorkflowType,
			StartedEventId: id, PreviousStartedEventId: s.previous, Attempt: 1, History: &historypb.History{Events: slices.Clone(s.history)},
			ScheduledTime: timestamppb.Now(), StartedTime: timestamppb.Now(),
		}
		return true
	})
	if r == nil {
		r = &workflowservice.PollWorkflowTaskQueueResponse{}
	}
	return r, nil
}

func (s *server) RespondWorkflowTaskCompleted(_ context.Context, r *workflowservice.RespondWorkflowTaskCompletedRequest) (_ *workflowservice.RespondWorkflowTaskCompletedResponse, err error) {
	s.update(func() {
		var ignore bool
		started := int64(len(s.history))
		if ignore, err = s.lost(); !ignore && ends(r.Commands) && len(s.buffered) > 0 {
			// The workflow has to see what is new first.
			ignore = true
			s.append(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_TASK_FAILED, Attributes: &historypb.HistoryEvent_WorkflowTaskFailedEventAttributes{
				WorkflowTaskFailedEventAttributes: &historypb.WorkflowTaskFailedEventAttributes{ScheduledEventId: started - 1, StartedEventId: started, Cause: enumspb.WORKFLOW_TASK_FAILED_CAUSE_UNHANDLED_COMMAND},
			}})
		} else if ignore {
			s.append(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_TASK_TIMED_OUT, Attributes: &historypb.HistoryEvent_WorkflowTaskTimedOutEventAttributes{
				WorkflowTaskTimedOutEventAttributes: &historypb.WorkflowTaskTimedOutEventAttributes{ScheduledEventId: started - 1, StartedEventId: started},
			}})
		} else {
			s.previous = started
			completed := s.append(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_TASK_COMPLETED, Attributes: &historypb.HistoryEvent_WorkflowTaskCompletedEventAttributes{
				WorkflowTaskCompletedEventAttributes: &historypb.WorkflowTaskCompletedEventAttributes{ScheduledEventId: started - 1, StartedEventId: started, SdkMetadata: r.SdkMetadata},
			}})
			for _, c := range r.Commands {
				s.command(c, completed)
			}
		}
		s.task = 0
		if s.closed {
			return
		}
		if events := s.buffered; ignore || len(events) > 0 {
			s.buffered = nil
			s.append(events...)
			s.schedule()
		}
	})
	return &workflowservice.RespondWorkflowTaskCompletedResponse{}, err
}

func ends(commands []*commandpb.Command) bool {
	return slices.ContainsFunc(commands, func(c *commandpb.Command) bool {
		return c.CommandType == enumspb.COMMAND_TYPE_COMPLETE_WORKFLOW_EXECUTION || c.CommandType == enumspb.COMMAND_TYPE_FAIL_WORKFLOW_EXECUTION || c.CommandType == enumspb.COMMAND_TYPE_CANCEL_WORKFLOW_EXECUTION
	})
}

func (s *server) command(c *commandpb.Command, completed int64) {
	e := &historypb.HistoryEvent{UserMetadata: c.UserMetadata}
	switch c.CommandType {
	case enumspb.COMMAND_TYPE_SCHEDULE_ACTIVITY_TASK:
		a := c.GetScheduleActivityTaskCommandAttributes()
		e.EventType = enumspb.EVENT_TYPE_ACTIVITY_TASK_SCHEDULED
		attrs := &historypb.ActivityTaskScheduledEventAttributes{
			ActivityId: a.ActivityId, ActivityType: a.ActivityType, TaskQueue: a.TaskQueue, Input: a.Input, Header: a.Header,
			ScheduleToCloseTimeout: a.ScheduleToCloseTimeout, ScheduleToStartTimeout: a.ScheduleToStartTimeout, StartToCloseTimeout: a.StartToCloseTimeout,
			HeartbeatTimeout: a.HeartbeatTimeout, RetryPolicy: a.RetryPolicy, WorkflowTaskCompletedEventId: completed,
		}
		e.Attributes = &historypb.HistoryEvent_ActivityTaskScheduledEventAttributes{ActivityTaskScheduledEventAttributes: attrs}
		s.attempts[s.append(e)] = &attempt{ActivityTaskScheduledEventAttributes: attrs, number: 1}
		return
	case enumspb.COMMAND_TYPE_REQUEST_CANCEL_ACTIVITY_TASK:
		id := c.GetRequestCancelActivityTaskCommandAttributes().ScheduledEventId
		if a := s.attempts[id]; a != nil {
			a.cancel = true
		}
		e.EventType = enumspb.EVENT_TYPE_ACTIVITY_TASK_CANCEL_REQUESTED
		e.Attributes = &historypb.HistoryEvent_ActivityTaskCancelRequestedEventAttributes{ActivityTaskCancelRequestedEventAttributes: &historypb.ActivityTaskCancelRequestedEventAttributes{ScheduledEventId: id, WorkflowTaskCompletedEventId: completed}}
	case enumspb.COMMAND_TYPE_START_TIMER:
		a := c.GetStartTimerCommandAttributes()
		e.EventType = enumspb.EVENT_TYPE_TIMER_STARTED
		e.Attributes = &historypb.HistoryEvent_TimerStartedEventAttributes{TimerStartedEventAttributes: &historypb.TimerStartedEventAttributes{TimerId: a.TimerId, StartToFireTimeout: a.StartToFireTimeout, WorkflowTaskCompletedEventId: completed}}
		id := s.append(e)
		time.AfterFunc(a.StartToFireTimeout.AsDuration(), func() {
			s.update(func() {
				s.happen(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_TIMER_FIRED, Attributes: &historypb.HistoryEvent_TimerFiredEventAttributes{TimerFiredEventAttributes: &historypb.TimerFiredEventAttributes{TimerId: a.TimerId, StartedEventId: id}}})
			})
		})
		return
	case enumspb.COMMAND_TYPE_RECORD_MARKER:
		a := c.GetRecordMarkerCommandAttributes()
		e.EventType = enumspb.EVENT_TYPE_MARKER_RECORDED
		e.Attributes = &historypb.HistoryEvent_MarkerRecordedEventAttributes{MarkerRecordedEventAttributes: &historypb.MarkerRecordedEventAttributes{MarkerName: a.MarkerName, Details: a.Details, Header: a.Header, Failure: a.Failure, WorkflowTaskCompletedEventId: completed}}
	case enumspb.COMMAND_TYPE_COMPLETE_WORKFLOW_EXECUTION:
		s.closed = true
		e.EventType = enumspb.EVENT_TYPE_WORKFLOW_EXECUTION_COMPLETED
		e.Attributes = &historypb.HistoryEvent_WorkflowExecutionCompletedEventAttributes{WorkflowExecutionCompletedEventAttributes: &historypb.WorkflowExecutionCompletedEventAttributes{Result: c.GetCompleteWorkflowExecutionCommandAttributes().Result, WorkflowTaskCompletedEventId: completed}}
	case enumspb.COMMAND_TYPE_CANCEL_WORKFLOW_EXECUTION:
		s.closed = true
		e.EventType = enumspb.EVENT_TYPE_WORKFLOW_EXECUTION_CANCELED
		e.Attributes = &historypb.HistoryEvent_WorkflowExecutionCanceledEventAttributes{WorkflowExecutionCanceledEventAttributes: &historypb.WorkflowExecutionCanceledEventAttributes{WorkflowTaskCompletedEventId: completed}}
	case enumspb.COMMAND_TYPE_FAIL_WORKFLOW_EXECUTION:
		s.fail(c.GetFailWorkflowExecutionCommandAttributes().Failure, completed)
		return
	default:
		s.break_(fmt.Sprint("unexpected command ", c.CommandType))
		return
	}
	s.append(e)
}

func (s *server) fail(f *failurepb.Failure, completed int64) {
	s.closed = true
	s.append(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_WORKFLOW_EXECUTION_FAILED, Attributes: &historypb.HistoryEvent_WorkflowExecutionFailedEventAttributes{WorkflowExecutionFailedEventAttributes: &historypb.WorkflowExecutionFailedEventAttributes{Failure: f, WorkflowTaskCompletedEventId: completed}}})
}

// break_ ends a workflow that a real server would have retried forever.
func (s *server) break_(why string) {
	s.broken = why
	s.fail(&failurepb.Failure{Message: why, FailureInfo: &failurepb.Failure_ServerFailureInfo{}}, int64(len(s.history)))
}

func (s *server) RespondWorkflowTaskFailed(_ context.Context, r *workflowservice.RespondWorkflowTaskFailedRequest) (*workflowservice.RespondWorkflowTaskFailedResponse, error) {
	s.update(func() { s.break_(r.Cause.String() + ": " + r.Failure.GetMessage()) })
	return &workflowservice.RespondWorkflowTaskFailedResponse{}, nil
}

func (s *server) PollActivityTaskQueue(ctx context.Context, _ *workflowservice.PollActivityTaskQueueRequest) (r *workflowservice.PollActivityTaskQueueResponse, _ error) {
	s.wait(ctx, func() bool {
		for id := int64(1); id <= int64(len(s.history)); id++ {
			a := s.attempts[id]
			if a == nil || a.running || s.closed {
				continue
			}
			a.running = true
			r = &workflowservice.PollActivityTaskQueueResponse{
				TaskToken: []byte(strconv.FormatInt(id, 10)), WorkflowNamespace: "default", WorkflowType: s.history[0].GetWorkflowExecutionStartedEventAttributes().WorkflowType,
				WorkflowExecution: &commonpb.WorkflowExecution{WorkflowId: "id", RunId: "run"}, ActivityType: a.ActivityType, ActivityId: a.ActivityId, Input: a.Input, Header: a.Header,
				HeartbeatDetails: a.details, Attempt: a.number, ScheduledTime: timestamppb.Now(), StartedTime: timestamppb.Now(), CurrentAttemptScheduledTime: timestamppb.Now(),
				ScheduleToCloseTimeout: a.ScheduleToCloseTimeout, StartToCloseTimeout: a.StartToCloseTimeout, HeartbeatTimeout: a.HeartbeatTimeout, RetryPolicy: a.RetryPolicy,
			}
			return true
		}
		return false
	})
	if r == nil {
		r = &workflowservice.PollActivityTaskQueueResponse{}
	}
	return r, nil
}

// finish handles the answer of an activity. The event is nil if it is to be tried again.
func (s *server) finish(token []byte, details *commonpb.Payloads, event func(id int64, a *attempt) *historypb.HistoryEvent) (err error) {
	s.update(func() {
		id, _ := strconv.ParseInt(string(token), 10, 64)
		a := s.attempts[id]
		if a == nil || s.closed {
			err = status.Error(codes.NotFound, "no such activity")
			return
		}
		if details != nil {
			a.details = details
		}
		var ignore bool
		ignore, err = s.lost()
		var e *historypb.HistoryEvent
		if !ignore {
			e = event(id, a)
		}
		if e == nil {
			a.running, a.number = false, a.number+1
			return
		}
		delete(s.attempts, id)
		s.happen(&historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_ACTIVITY_TASK_STARTED, Attributes: &historypb.HistoryEvent_ActivityTaskStartedEventAttributes{ActivityTaskStartedEventAttributes: &historypb.ActivityTaskStartedEventAttributes{ScheduledEventId: id, Attempt: a.number}}}, e)
	})
	return err
}

func (s *server) RespondActivityTaskCompleted(_ context.Context, r *workflowservice.RespondActivityTaskCompletedRequest) (*workflowservice.RespondActivityTaskCompletedResponse, error) {
	return &workflowservice.RespondActivityTaskCompletedResponse{}, s.finish(r.TaskToken, nil, func(id int64, a *attempt) *historypb.HistoryEvent {
		return &historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_ACTIVITY_TASK_COMPLETED, Attributes: &historypb.HistoryEvent_ActivityTaskCompletedEventAttributes{ActivityTaskCompletedEventAttributes: &historypb.ActivityTaskCompletedEventAttributes{Result: r.Result, ScheduledEventId: id}}}
	})
}

func (s *server) RespondActivityTaskFailed(_ context.Context, r *workflowservice.RespondActivityTaskFailedRequest) (*workflowservice.RespondActivityTaskFailedResponse, error) {
	return &workflowservice.RespondActivityTaskFailedResponse{}, s.finish(r.TaskToken, r.LastHeartbeatDetails, func(id int64, a *attempt) *historypb.HistoryEvent {
		if n := a.RetryPolicy.MaximumAttempts; !r.Failure.GetApplicationFailureInfo().GetNonRetryable() && (n == 0 || a.number < n) {
			return nil
		}
		return &historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_ACTIVITY_TASK_FAILED, Attributes: &historypb.HistoryEvent_ActivityTaskFailedEventAttributes{ActivityTaskFailedEventAttributes: &historypb.ActivityTaskFailedEventAttributes{Failure: r.Failure, ScheduledEventId: id, RetryState: enumspb.RETRY_STATE_MAXIMUM_ATTEMPTS_REACHED}}}
	})
}

func (s *server) RespondActivityTaskCanceled(_ context.Context, r *workflowservice.RespondActivityTaskCanceledRequest) (*workflowservice.RespondActivityTaskCanceledResponse, error) {
	return &workflowservice.RespondActivityTaskCanceledResponse{}, s.finish(r.TaskToken, nil, func(id int64, a *attempt) *historypb.HistoryEvent {
		return &historypb.HistoryEvent{EventType: enumspb.EVENT_TYPE_ACTIVITY_TASK_CANCELED, Attributes: &historypb.HistoryEvent_ActivityTaskCanceledEventAttributes{ActivityTaskCanceledEventAttributes: &historypb.ActivityTaskCanceledEventAttributes{Details: r.Details, ScheduledEventId: id}}}
	})
}

func (s *server) RecordActivityTaskHeartbeat(_ context.Context, r *workflowservice.RecordActivityTaskHeartbeatRequest) (*workflowservice.RecordActivityTaskHeartbeatResponse, error) {
	out := &workflowservice.RecordActivityTaskHeartbeatResponse{}
	s.update(func() {
		id, _ := strconv.ParseInt(string(r.TaskToken), 10, 64)
		if a := s.attempts[id]; a != nil {
			a.details, out.CancelRequested = r.Details, a.cancel
		}
	})
	return out, nil
}

func (s *server) ShutdownWorker(context.Context, *workflowservice.ShutdownWorkerRequest) (*workflowservice.ShutdownWorkerResponse, error) {
	return &workflowservice.ShutdownWorkerResponse{}, nil
}
