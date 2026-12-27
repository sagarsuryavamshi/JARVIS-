export type InterfaceMode = "immersive" | "chat";

export type OperationalState =
  | "connecting"
  | "ready"
  | "listening"
  | "thinking"
  | "speaking"
  | "executing"
  | "planning"
  | "researching"
  | "analyzing"
  | "generating"
  | "recovering"
  | "verifying"
  | "cancelling"
  | "cancelled"
  | "complete"
  | "approval"
  | "error"
  | "muted"
  | "disconnected";

export type ReducedMotionPreference = "auto" | "reduced" | "full";

export type DashboardTab = "memory" | "vision" | "tasks";

export type VerificationStatus =
  | "verified"
  | "partially_verified"
  | "unverified"
  | "failed"
  | "not_applicable";

export type TaskProgressState =
  | "queued"
  | "planning"
  | "running"
  | "waiting_for_approval"
  | "waiting_for_clarification"
  | "paused"
  | "recovering"
  | "verifying"
  | "completed"
  | "partially_completed"
  | "failed"
  | "cancelling"
  | "cancelled";

export type TaskActivityState =
  | "planning"
  | "researching"
  | "analyzing"
  | "generating"
  | "executing"
  | "recovering"
  | "verifying"
  | "cancelling"
  | "approval"
  | "complete"
  | "error"
  | "ready";

export interface TaskStepProgress {
  step_id: string;
  title: string;
  status: string;
  verification_status: VerificationStatus;
  activity: string;
  error?: string | null;
}

export interface TaskResultReference {
  type?: string;
  label?: string;
  path?: string;
  url?: string;
  verified?: boolean;
  app?: string;
}

export interface TrackedTaskProgress {
  task_id: string;
  conversation_id: string;
  title: string;
  description: string;
  category?: string;
  complexity?: string;
  state: TaskProgressState | string;
  activity: TaskActivityState | string;
  current_step_id?: string | null;
  current_step?: string | null;
  completed_steps: number;
  total_steps: number;
  known_total: boolean;
  progress: number | null;
  started_at?: string;
  updated_at?: string;
  completed_at?: string | null;
  cancellable: boolean;
  cancelling?: boolean;
  verification_status: VerificationStatus;
  verification_summary?: string;
  error?: string | null;
  result_references: TaskResultReference[];
  event_seq: number;
  eligible: boolean;
  steps: TaskStepProgress[];
  pending_approval?: PendingApproval | null;
  last_message?: string;
  client_received_at_ms?: number;
}

export interface TaskProgressEnvelopePayload {
  event_id?: string;
  event?: string;
  legacy_event?: string;
  seq?: number;
  task_id: string;
  conversation_id?: string;
  session_id?: string;
  activity?: string;
  verification_status?: VerificationStatus;
  message?: string;
  step_id?: string | null;
  task?: TrackedTaskProgress | null;
}

export interface PendingApproval {
  approval_id?: string | null;
  task_id?: string | null;
  tool_name?: string;
  summary: string;
  session_id?: string;
  arguments?: Record<string, unknown>;
  risk_level?: string;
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

export interface SearchSourceItem {
  index?: number;
  kind?: "search" | "webpage" | "document";
  title: string;
  url: string;
  canonical_url?: string;
  domain: string;
  site_name: string;
  favicon_url?: string | null;
  author?: string | null;
  published_at?: string | null;
  reading_status?: "complete" | "partial" | "restricted" | "failed" | "ocr" | "downloaded";
  status_reason?: string | null;
  section_heading?: string | null;
  extraction_method?: string;
  word_count?: number;
  file_name?: string;
  file_path?: string;
  file_ext?: string;
  file_size_bytes?: number;
  page_count?: number | null;
  used_ocr?: boolean;
  provider?: string;
  retrieved_at?: string;
  browser_source?: "personal_chrome" | "managed_playwright" | "web";
  tab_number?: number;
  snippet?: string;
}

export interface BrowserTabItem {
  tab_index: number;
  title: string;
  url: string;
  domain: string;
  active: boolean;
  browser_type: "personal_chrome" | "managed_playwright";
  sensitive_blocked?: boolean;
  sensitive_reason?: string | null;
  likely_authenticated?: boolean;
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
  sources?: SearchSourceItem[];
  latencyMs?: number;
  error?: string | null;
  stopped?: boolean;
}

export type MemoryUiCategory =
  | "personal_info"
  | "preferences"
  | "education"
  | "projects"
  | "programming_preferences"
  | "important_dates"
  | "relationships"
  | "custom_instructions"
  | "general";

export interface MemoryItem {
  id: string;
  category: string;
  ui_category?: MemoryUiCategory | string;
  content: string;
  source_type?: string;
  source_ref?: string | null;
  personality_id?: string;
  confidence?: number;
  importance?: number;
  is_confirmed?: boolean;
  pinned?: boolean;
  metadata?: Record<string, unknown>;
  created_at: string;
  updated_at?: string | null;
  score?: number;
}

export interface MemoryStats {
  enabled: boolean;
  total_memories: number;
  by_category: Record<string, number>;
  by_ui_category?: Record<string, number>;
  pinned_count?: number;
  total_projects?: number;
  total_tasks?: number;
}

export interface MemoryExportPayload {
  version?: number;
  exported_at?: string;
  enabled?: boolean;
  memories: MemoryItem[];
}

export interface VisionCameraInfo {
  index: number;
  name: string;
  backend?: string;
  active?: boolean;
}

export interface VisionWindowInfo {
  window_id: number;
  owner: string;
  title: string;
  bounds?: { x: number; y: number; width: number; height: number };
}

export interface VisionStatus {
  vision_model?: string;
  vision_model_loaded?: boolean;
  vision_model_info?: {
    model?: string;
    available?: boolean;
    ollama_reachable?: boolean;
    preferred_compute_note?: string;
    ocr_fallback_ready?: boolean;
    reason?: string;
  };
  ocr_capabilities?: {
    os_family?: string;
    active_backend?: string;
    engines?: Array<{ name: string; available: boolean }>;
  };
  permissions?: {
    screen_recording?: boolean;
    camera?: boolean;
    accessibility?: boolean;
  };
  detailed_permissions?: Record<string, DetailedPermissionItem>;
  displays?: Array<Record<string, unknown>>;
  screen_session?: {
    active?: boolean;
    mode?: string;
    last_capture_at?: string | null;
  };
  camera?: {
    active?: boolean;
    device_index?: number | null;
    device_name?: string | null;
    started_at?: string | null;
  };
  gesture?: Record<string, unknown>;
}

export interface VisionScreenCaptureResult {
  frame_id: string;
  preview_data_url: string;
  width: number;
  height: number;
  app_name?: string | null;
  window_title?: string | null;
  capture_mode?: string;
}

export interface VisionCameraFrameResult {
  frame_id?: string;
  preview_data_url: string;
  width: number;
  height: number;
}

export interface VisionAnalysisResult {
  frame_id?: string;
  summary: string;
  ocr_text?: string;
  errors_detected?: string[];
  route_used?: string;
  confidence?: number;
  latency_ms?: number;
  model_used?: string;
  source?: string;
}

export interface AgentStepItem {
  step_id: string;
  title: string;
  description?: string;
  tool_name?: string | null;
  arguments?: Record<string, unknown>;
  risk_level?: string;
  status: string;
  result_output?: string;
  verified?: boolean;
  attempts?: number;
  error?: string | null;
  idempotent?: boolean;
}

export interface AgentTaskItem {
  task_id: string;
  objective: string;
  state: string;
  autonomy_mode: string;
  session_id?: string;
  personality_id?: string;
  progress?: number;
  final_summary?: string | null;
  error?: string | null;
  tool_calls_used?: number;
  created_at: string;
  updated_at?: string | null;
  completed_at?: string | null;
  plan?: {
    objective?: string;
    reasoning_summary?: string;
    steps: AgentStepItem[];
  } | null;
  pending_approval?: PendingApproval | null;
}

export interface AgentToolEvent {
  id: string;
  task_id?: string | null;
  step_id?: string | null;
  state?: string | null;
  event?: string | null;
  message: string;
  progress?: number | null;
  timestamp: string;
}

export type SettingsCategoryId =
  | "general"
  | "appearance"
  | "orb"
  | "ai"
  | "voice"
  | "mic"
  | "floating"
  | "chat"
  | "privacy"
  | "browser"
  | "vision"
  | "shortcuts"
  | "performance"
  | "system"
  | "developer"
  | "about";

export interface StarlightThemeSettings {
  preset: "off" | "minimal" | "balanced" | "cinematic" | "custom";
  enabled: boolean;
  star_density: number;
  star_brightness: number;
  star_size: number;
  twinkle_intensity: number;
  movement_speed: number;
  particle_density: number;
  ambient_glow: number;
  cursor_interaction: boolean;
  parallax_intensity: number;
}

export interface OrbColorSettings {
  preset: string;
  primary: string;
  secondary: string;
  highlight: string;
  energy: string;
  glow: string;
  particle: string;
  brightness: number;
  saturation: number;
  glow_intensity: number;
  aura_intensity?: number;
  transparency: number;
  color_blend: number;
  edge_illumination: number;
  internal_luminosity: number;
}

export interface CustomOrbPreset {
  id: string;
  name: string;
  colors: OrbColorSettings;
}

export interface OrbAnimationSettings {
  preset: "minimal" | "balanced" | "dynamic" | "custom";
  orb_size: number;
  idle_breathing: number;
  deformation_strength: number;
  energy_speed: number;
  floating_movement: number;
  audio_sensitivity: number;
  speaking_intensity: number;
  listening_intensity: number;
  executing_intensity: number;
  particle_quantity: number;
  transition_speed: number;
}

export interface FullAppSettings {
  schema_version: number;
  general: {
    launch_at_login: boolean;
    start_minimized: boolean;
    startup_mode: "remember" | "desktop" | "floating" | "background";
    last_app_mode: "desktop" | "floating" | "background";
    default_personality: "jarvis" | "friday";
    remember_last_personality: boolean;
    restore_last_conversation: boolean;
    close_behavior: "minimize_to_tray" | "quit";
    opening_animation: boolean;
    startup_greeting: boolean;
    personal_chrome_youtube?: boolean;
    download_directories?: string[];
    max_download_mb?: number;
    display_name?: string;
  };
  appearance: {
    theme: "midnight_black" | "warm_ivory" | "soft_grey" | "winter_charcoal" | "system";
    reduced_motion: "auto" | "reduced" | "full";
    dark_starlight: StarlightThemeSettings;
    light_starlight: StarlightThemeSettings;
  };
  orb: {
    jarvis: OrbColorSettings;
    friday: OrbColorSettings;
    animation: OrbAnimationSettings;
    custom_presets: CustomOrbPreset[];
  };
  ai: {
    active_model: string;
    default_model: string;
    selection_mode?: "manual" | "automatic";
    performance_profile?: "fast" | "balanced" | "maximum_intelligence";
    vision_model?: string | null;
    embedding_model?: string | null;
    last_working_config?: Record<string, unknown> | null;
    num_ctx: number;
    temperature: number;
    top_p: number;
    num_predict: number;
    response_style: "concise" | "balanced" | "detailed" | "technical" | "custom";
    response_language: "auto" | "en" | "hi" | "hinglish";
    custom_instructions: string;
  };
  voice: {
    tts_engine: "auto" | "qwen3-tts" | "chatterbox" | "kokoro" | "macos" | "windows-sapi";
    performance_mode: "balanced" | "max_quality" | "low_latency" | "low_memory";
    expression_intensity: number;
    natural_expressions: boolean;
    auto_language_detection: boolean;
    jarvis_voice: string;
    jarvis_speed: number;
    jarvis_volume: number;
    friday_voice: string;
    friday_speed: number;
    friday_volume: number;
    output_device: string | null;
    auto_fallback_device?: boolean;
    auto_speak_replies: boolean;
    speak_typed_replies: boolean;
    startup_greeting_text: string;
  };
  mic: {
    input_device: string | null;
    auto_fallback_device?: boolean;
    vad_threshold: number;
    noise_suppression: boolean;
    echo_cancellation: boolean;
    wake_word_enabled: boolean;
    kws_threshold: number;
    shift_interrupt_enabled: boolean;
    owner_only_mode: boolean;
    guest_mode: boolean;
  };
  floating: {
    enabled: boolean;
    orb_size: "small" | "medium" | "large" | "xlarge";
    orb_opacity: number;
    always_on_top: boolean;
    position_locked: boolean;
    edge_snap: boolean;
    remember_position: boolean;
    auto_hide_fullscreen: boolean;
    response_bubbles_enabled: boolean;
    response_bubble_seconds: number;
    quick_chat_scale: "compact" | "standard" | "large";
    exclude_from_capture: boolean;
  };
  chat: {
    default_mode: "immersive" | "chat";
    font_size: "sm" | "md" | "lg";
    message_spacing: "compact" | "comfortable" | "spacious";
    conversation_width: "narrow" | "medium" | "wide";
    show_timestamps: boolean;
    auto_scroll: boolean;
    auto_titles: boolean;
    syntax_highlighting: boolean;
    code_line_wrap: boolean;
    enter_to_send: boolean;
    restore_drafts: boolean;
    temporary_default: boolean;
  };
  privacy: {
    memory_enabled: boolean;
    memory_auto_extract: boolean;
    conversation_retention_days: number;
    task_retention_days: number;
    autonomy_mode: "assisted" | "intelligent" | "autonomous";
    voice_enabled?: boolean;
    camera_enabled?: boolean;
    screen_understanding_enabled?: boolean;
    browser_integration_enabled?: boolean;
    clipboard_enabled?: boolean;
    authorized_folders?: Array<{ path: string; access: "read_only" | "read_write"; label?: string }>;
  };
  browser?: {
    preferred_browser_source: "auto" | "personal_chrome" | "managed";
    managed_browser_enabled?: boolean;
    http_only_webpage_reading?: boolean;
    idle_browser_cleanup_seconds?: number;
    allow_personal_chrome_tabs: boolean;
    allow_personal_chrome_reading: boolean;
    allow_multi_tab_comparison: boolean;
    max_comparison_tabs: number;
    allow_browser_screen_analysis?: boolean;
    blocked_domains: string[];
    web_search_enabled?: boolean;
    preferred_search_provider?: "auto" | "duckduckgo_lite" | "duckduckgo_html" | "bing_rss" | "bing_news_rss" | "wikipedia" | "playwright_ddg";
    search_cache_enabled?: boolean;
    default_research_mode?: "quick" | "standard" | "detailed";
    research_max_sources?: number;
    research_reports_dir?: string;
    downloads_enabled?: boolean;
    default_download_dir?: string;
    allowed_download_formats?: string[];
    confirm_before_download?: boolean;
    diagnostics_enabled?: boolean;
    diagnostics_retention_days?: number;
  };
  vision: {
    default_camera: number;
    default_display?: number;
    auto_fallback_camera?: boolean;
    camera_resolution: "480p" | "720p" | "1080p";
    mirror_preview: boolean;
    analysis_quality: "fast" | "balanced" | "high";
    ocr_threshold: number;
    exclude_overlay_from_captures: boolean;
    camera_indicator: boolean;
    transient_screenshots_only: boolean;
  };
  shortcuts: {
    bindings: Record<string, string>;
  };
  performance: {
    profile: "maximum" | "balanced" | "battery" | "custom";
    graphics_quality: "high" | "medium" | "low";
    max_fps: number;
    idle_fps: number;
    resolution_scale: number;
    particle_density: number;
    shader_quality: "high" | "standard";
    pause_when_hidden: boolean;
    gpu_heavy_effects: boolean;
  };
  notifications: {
    enabled: boolean;
    task_completed: boolean;
    task_failed: boolean;
    permission_required: boolean;
    backend_disconnected: boolean;
    timer_completed: boolean;
  };
  developer: {
    debug_mode: boolean;
    log_level: "DEBUG" | "INFO" | "WARNING" | "ERROR";
  };
}

export interface HardwareIntelligenceProfile {
  schema_version: string;
  captured_at: string;
  detection_duration_ms: number;
  confidence: "high" | "medium" | "low";
  from_cache?: boolean;
  os_info: {
    os_name: string;
    os_version: string;
    os_family: string;
    os_architecture: string;
    process_architecture: string;
    platform_target: string;
    native_execution?: boolean | null;
    translated_execution?: boolean | null;
    translation_layer?: string | null;
  };
  processor: {
    manufacturer: string;
    model: string;
    architecture: string;
    physical_cores?: number | null;
    logical_cores?: number | null;
    instruction_sets?: string[];
  };
  memory: {
    total_physical_gb?: number | null;
    available_physical_gb?: number | null;
    used_physical_gb?: number | null;
    utilization_percent?: number | null;
    unified_memory: boolean;
    memory_pressure: string;
  };
  gpus: Array<{
    name: string;
    manufacturer: string;
    gpu_type: string;
    dedicated_vram_gb?: number | null;
    available_vram_gb?: number | null;
    shared_memory_gb?: number | null;
    unified_memory: boolean;
    recommended_working_set_gb?: number | null;
    driver_version?: string | null;
    acceleration_interfaces: string[];
  }>;
  storage: {
    primary_total_gb?: number | null;
    primary_available_gb?: number | null;
    separate_model_volume?: boolean;
    volumes?: Array<{
      role: string;
      path: string;
      total_gb?: number | null;
      available_gb?: number | null;
      separate_from_app_volume?: boolean;
    }>;
  };
  accelerations: Array<{
    backend: string;
    hardware_present: boolean;
    driver_available?: boolean | null;
    runtime_installed: boolean;
    verified_available: boolean;
    status: string;
    notes: string;
  }>;
  runtimes: Array<{
    runtime_id: string;
    category: string;
    installed: boolean;
    ready: boolean;
    supported_acceleration: string[];
    detail: string;
  }>;
  ollama_status: {
    reachable: boolean;
    configured_model: string;
    vision_model: string;
    installed_models: string[];
    running_models: Array<{ name: string; size_gb?: number; size_vram_gb?: number }>;
    error?: string | null;
  };
  limitations?: string[];
}
export interface DetailedPermissionItem {
  label: string;
  status: "granted" | "denied" | "not_requested" | "restricted" | "unknown";
  granted: boolean;
  reason: string;
  backend?: string;
  settings_url?: string;
}

export interface ModelRecommendationReport {
  selection_mode: "manual" | "automatic";
  performance_profile: "fast" | "balanced" | "maximum_intelligence";
  preserves_existing_configuration: boolean;
  current_configuration: Record<string, string | null>;
  recommended_configuration: Record<string, string | null>;
  effective_configuration: Record<string, string | null>;
  active_llm_status?: {
    model_id: string;
    status_label: string;
    estimated_runtime_memory_gb: number;
    acceleration_used: string;
    explanation: string;
  };
  recommended_llm_status?: {
    model_id: string;
    status_label: string;
    estimated_runtime_memory_gb: number;
    acceleration_used: string;
    explanation: string;
  };
  components?: Record<
    string,
    Array<{
      model_id: string;
      runtime_name: string;
      installed: boolean;
      active: boolean;
      compatible: boolean;
      runtime_ready: boolean;
      practicality: string;
      status_label: string;
      estimated_runtime_memory_gb: number;
      acceleration_used: string;
      explanation: string;
      warnings: string[];
    }>
  >;
  memory_budget?: {
    estimated_peak_total_gb: number;
    explanation: string;
    fits_unified_or_system_ram: boolean;
    fits_dedicated_vram?: boolean | null;
  };
  embedding_compatibility?: {
    configured_model: string;
    compatible_without_migration: boolean;
    migration_required: boolean;
    message: string;
  };
  limitations?: string[];
}

export interface ManagedPermissionRecord {
  permission_id: string;
  label: string;
  description: string;
  feature: string;
  platform: string;
  level: "routine" | "persistent_preference" | "critical";
  os_status: string;
  user_preference: boolean | null;
  effective_status: string;
  effective_allowed: boolean;
  last_verified_at: string;
  available_action: string;
  persistent_supported: boolean;
  os_confirmation_required: boolean;
  per_action_approval_required: boolean;
  settings_url?: string | null;
  preference_key?: string | null;
  note?: string;
}

export interface SettingsRuntimeInfo {
  app_name: string;
  app_version: string;
  active_phase: string;
  platform: {
    system: string;
    release: string;
    machine: string;
    python: string;
  };
  ollama: {
    reachable: boolean;
    base_url: string;
    configured_model: string;
    available_models: string[];
  };
  services?: Record<string, { label: string; available: boolean; detail: string }>;
  voices: Array<{ id: string; label: string; lang: string }>;
  tts_engines?: Record<string, { label: string; available: boolean; role: string }>;
  input_devices: Array<{
    index: number;
    name: string;
    device_id?: string;
    host_api?: string;
    is_default?: boolean;
    device_category?: string;
  }>;
  output_devices: Array<{
    index: number;
    name: string;
    device_id?: string;
    host_api?: string;
    is_default?: boolean;
    device_category?: string;
  }>;
  detailed_permissions?: Record<string, DetailedPermissionItem>;
  permission_records?: ManagedPermissionRecord[];
  authorized_folders?: Array<{ path: string; access: "read_only" | "read_write"; label: string; exists: boolean }>;
  hardware_intelligence?: HardwareIntelligenceProfile;
  model_recommendations?: ModelRecommendationReport;
  unsupported_options: string[];
  restart_required_fields: string[];
}
