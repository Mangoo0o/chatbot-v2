import {
  type Dispatch,
  type SetStateAction,
  useCallback,
  useEffect,
  useRef,
  useState,
} from 'react';
import type {
  ClinicalThread,
  FeedbackReasonTag,
  UserRole,
} from '../data/clinicalData';

export interface UseFeedbackRatingsOptions {
  currentUserId: string | null;
  role: UserRole;
  isKnowledgeMemoryOpen: boolean;
  threads: ClinicalThread[];
  setThreads: Dispatch<SetStateAction<ClinicalThread[]>>;
  onRefreshKnowledge: () => void;
  announce: (message: string) => void;
}

export function useFeedbackRatings({
  currentUserId,
  role,
  isKnowledgeMemoryOpen,
  threads,
  setThreads,
  onRefreshKnowledge,
  announce,
}: UseFeedbackRatingsOptions) {
  const [pendingRatingIds, setPendingRatingIds] = useState<ReadonlySet<string>>(
    () => new Set<string>(),
  );
  const abortMapRef = useRef<Map<string, AbortController>>(new Map());
  const seqMapRef = useRef<Map<string, number>>(new Map());
  const threadsRef = useRef<ClinicalThread[]>(threads);

  useEffect(() => {
    threadsRef.current = threads;
  }, [threads]);

  const cancelAllRatings = useCallback(() => {
    for (const ctrl of abortMapRef.current.values()) {
      ctrl.abort();
    }
    abortMapRef.current.clear();
    seqMapRef.current.clear();
    setPendingRatingIds(new Set<string>());
  }, []);

  useEffect(() => {
    cancelAllRatings();
  }, [currentUserId, cancelAllRatings]);

  useEffect(() => () => cancelAllRatings(), [cancelAllRatings]);

  const setMessageBusy = useCallback((messageId: string, busy: boolean) => {
    setPendingRatingIds(prev => {
      const next = new Set(prev);
      if (busy) {
        next.add(messageId);
      } else {
        next.delete(messageId);
      }
      return next;
    });
  }, []);

  const rateAssistantTurn = useCallback(
    async ({
      messageId,
      rating,
      reasonTag,
    }: {
      messageId: string;
      rating: 'up' | 'down' | null;
      reasonTag?: FeedbackReasonTag;
    }) => {
      if (!currentUserId || !messageId || messageId.startsWith('assistant-')) {
        return;
      }

      abortMapRef.current.get(messageId)?.abort();
      const controller = new AbortController();
      abortMapRef.current.set(messageId, controller);
      const reqSeq = (seqMapRef.current.get(messageId) ?? 0) + 1;
      seqMapRef.current.set(messageId, reqSeq);
      setMessageBusy(messageId, true);

      let previousRating: 'up' | 'down' | null | undefined;
      let previousReason: string | undefined;
      for (const thread of threadsRef.current) {
        const found = thread.messages.find(m => m.id === messageId);
        if (found) {
          previousRating = found.userFeedback;
          previousReason = found.userReasonTag;
          break;
        }
      }

      const nextReason =
        rating === 'down'
          ? reasonTag !== undefined
            ? reasonTag
            : (previousReason ?? '')
          : '';

      setThreads(prev =>
        prev.map(t =>
          t.messages.some(m => m.id === messageId)
            ? {
                ...t,
                messages: t.messages.map(m =>
                  m.id === messageId
                    ? {...m, userFeedback: rating, userReasonTag: nextReason}
                    : m,
                ),
              }
            : t,
        ),
      );

      try {
        const res =
          rating === null
            ? await fetch(
                `/api/chat/feedback/${encodeURIComponent(messageId)}`,
                {
                  method: 'DELETE',
                  credentials: 'include',
                  signal: controller.signal,
                },
              )
            : await fetch('/api/chat/feedback', {
                method: 'POST',
                credentials: 'include',
                headers: {'Content-Type': 'application/json'},
                signal: controller.signal,
                body: JSON.stringify({
                  message_id: messageId,
                  rating,
                  reason_tag: nextReason,
                }),
              });

        if (controller.signal.aborted) {
          return;
        }
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        if (role === 'admin' && isKnowledgeMemoryOpen) {
          onRefreshKnowledge();
        }
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return;
        }
        if (seqMapRef.current.get(messageId) === reqSeq) {
          setThreads(prev =>
            prev.map(t =>
              t.messages.some(m => m.id === messageId)
                ? {
                    ...t,
                    messages: t.messages.map(m =>
                      m.id === messageId
                        ? {
                            ...m,
                            userFeedback: previousRating ?? null,
                            userReasonTag: previousReason,
                          }
                        : m,
                    ),
                  }
                : t,
            ),
          );
          announce('Could not save feedback rating. Please try again.');
        }
      } finally {
        if (seqMapRef.current.get(messageId) === reqSeq) {
          abortMapRef.current.delete(messageId);
          setMessageBusy(messageId, false);
        }
      }
    },
    [
      announce,
      currentUserId,
      isKnowledgeMemoryOpen,
      onRefreshKnowledge,
      role,
      setMessageBusy,
      setThreads,
    ],
  );

  return {pendingRatingIds, rateAssistantTurn, cancelAllRatings};
}
