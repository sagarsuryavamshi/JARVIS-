export type InterfaceMode = "immersive" | "chat";

export type OperationalState =
  | "connecting"
  | "ready"
  | "listening"
  | "thinking"
  | "speaking"
  | "executing"
  | "complete"
  | "approval"
  | "error"
  | "muted"
  | "disconnected";

export type ReducedMotionPreference = "auto" | "reduced" | "full";

export interface PendingApproval {
  approval_id?: string | null;
  task_id?: string | null;
  tool_name?: string;
  summary: string;
  session_id?: string;
}

export interface PersonalityProfileSummary {
  id: string;
  assistant_name: string;
  address_user_as?: string;
  wake_phrase: string;
  ui_accent: string;
  voice?: string;
}

export interface AudioMetrics {
  mic: number;
  playback: number;
  brightness?: number;
  rms?: number;
  peak?: number;
  low?: number;
  mid?: number;
  high?: number;
  speech?: number;
  silence_ms?: number;
  delta?: number;
  source?: "mic" | "tts" | "idle";
  seq?: number;
}

export interface MicState {
  enabled: boolean;
  active: boolean;
  muted: boolean;
  wake_word_active: boolean;
}

export interface OllamaState {
  reachable: boolean;
  model: string;
}

export interface BackendConnectionInfo {
  url: string;
  ws_url: string;
  token: string;
  status: string;
  port: number;
  python_path: string;
  pid: number | null;
  error: string | null;
}

export interface DesktopEnvelope {
  event_type: string;
  request_id?: string | null;
  timestamp: string;
  payload: Record<string, unknown>;
  error?: string | null;
}

export interface AttachmentMeta {
  id: string;
  conversation_id: string;
  name: string;
  ext: string;
  kind: "image" | "document" | "code";
  language: string;
  size_bytes: number;
  temporary?: boolean;
  thumbnail_data_url?: string | null;
  width?: number | null;
  height?: number | null;
  line_count?: number | null;
  page_count?: number | null;
  char_count?: number | null;
  preview_text?: string;
  warnings?: string[];
}

export interface ConversationSummary {
  id: string;
  title: string;
  is_auto_title: boolean;
  pinned: boolean;
  archived: boolean;
  temporary: boolean;
  personality_id: string;
  created_at: string;
  updated_at: string;
  message_count: number;
  preview: string;
  last_speaker: string;
}

export interface DesktopPreferences {
  restore_last_conversation: boolean;
  last_conversation_id: string;
  auto_speak_replies: boolean;
  show_timestamps: boolean;
}

export interface ChatMessage {
  id: string;
  conversationId?: string;
  role: "user" | "assistant";
  speaker: string;
  personalityId?: string;
  content: string;
  timestamp: string;
  streaming?: boolean;
  toolsUsed?: string[];
  attachments?: AttachmentMeta[];
  latencyMs?: number;
  error?: string | null;
  stopped?: boolean;
}
