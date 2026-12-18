// Autum Settings Window — model-agnostic live configuration UI.
// Pick any locally installed Ollama model for Brain/Chat, Vision, and Voice,
// adjust listening/privacy/desktop controls, and hot-reload Autum live.
import QtQuick
import QtQuick.Window
import QtQuick.Layouts
import QtQuick.Controls.Basic

Window {
    id: root
    title: "Autum Settings"
    width: 900
    height: 700
    minimumWidth: 720
    minimumHeight: 540
    visible: false
    transientParent: null
    flags: Qt.Window
    color: "#0b0f17"

    // Palette matching Autum's silver-ice holographic presence
    readonly property color bgCanvas: "#0b0f17"
    readonly property color bgCard: "#121926"
    readonly property color bgInput: "#0d131e"
    readonly property color bgHover: "#1b2638"
    readonly property color borderSubtle: "#223047"
    readonly property color borderFocus: "#7cc7e8"
    readonly property color textPrimary: "#e6eef8"
    readonly property color textSecondary: "#8ea3be"
    readonly property color accentIce: "#7cc7e8"
    readonly property color accentGlow: "#b4f0dc"
    readonly property color dangerSoft: "#e89aa6"

    property var installedModels: []
    property var visionSupport: ({})
    property bool probingVision: false
    property string visionProbeStatus: ""
    property var allowedDirsList: []
    property var extraIntegrations: []
    property var diagnosticChecks: []
    property var diagnosticProblems: []
    property string diagnosticOverall: ""
    property string selectedMode: "push_to_talk"
    property string lastSyncedPresenceMode: ""
    property string lastSyncedPresenceControlMode: ""
    property string lastSyncedPresencePersona: ""
    property real loadedApprovalTimeout: 20.0
    property int loadedApprovalSpinValue: 20
    property string statusText: ""
    property bool statusError: false
    property string dataDirValue: ""

    property var audioInputs: []
    property var audioOutputs: []
    property string selectedAudioInput: ""
    property string selectedAudioOutput: ""
    property string micTestText: ""
    property bool micTestOk: true
    property bool micTesting: false

    property var savedMemories: []
    property var memoryHealth: ({
        "backup_stale": false,
        "backup_error": "",
        "recovered_from_backup": false,
        "corrupt_backup": "",
        "has_backup": false,
        "load_failed": false
    })
    property var savedNotes: []
    property var recentTranscript: []

    property var setupMissingModels: []
    property bool setupOllamaReachable: true
    property real setupVramGb: 0
    property string pullingModel: ""
    property string pullStatusText: ""
    property int pullPercent: 0

    property string selectedVoiceBackend: "ollama"
    property var speechSpeakers: ["ryan", "aiden", "dylan", "eric", "serena", "vivian", "ono_anna", "sohee", "uncle_fu"]
    property string loadedAsrLanguage: "en"
    property var personasList: []
    property var orbStylesList: []
    property string selectedPersonaId: "autum"
    property bool personaAutoVoice: true
    property string styleVerbosity: "balanced"
    property string styleWarmth: "balanced"
    property string styleHumor: "dry_wit"
    property string styleDirectness: "balanced"
    property string styleCustomInstructions: ""
    property bool speechCppReachable: false
    property var speechCppModels: []
    property string speechCppHint: ""
    property string speechCppError: ""
    property string voiceTestText: ""
    property bool voiceTestOk: true
    property bool voiceTesting: false
    property string activeTab: "models"

    readonly property var activePersonaObj: {
        for (let i = 0; i < personasList.length; i++) {
            if (personasList[i] && personasList[i].id === selectedPersonaId)
                return personasList[i]
        }
        return personasList.length > 0 ? personasList[0] : null
    }
    readonly property string activePersonaName: activePersonaObj ? activePersonaObj.name : ((presence && presence.personaName) ? presence.personaName : "Autum")
    readonly property color activePersonaAccent: (activePersonaObj && activePersonaObj.bubble && activePersonaObj.bubble.accent_color)
                                                 ? activePersonaObj.bubble.accent_color
                                                 : root.accentIce

    function refreshPersonas() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.listPersonas === "function")
            personasList = settingsBridge.listPersonas() || []
        if (typeof settingsBridge.orbStyles === "function")
            orbStylesList = settingsBridge.orbStyles() || []
    }

    function selectTab(tabId) {
        activeTab = tabId
        flick.contentY = 0
        if (tabId === "memory")
            refreshMemoryAndNotes()
        else if (tabId === "personality")
            refreshPersonas()
        else if (tabId === "diagnostics")
            runSelfDiagnosis()
        else if (tabId === "voice" && selectedVoiceBackend === "speech_cpp")
            refreshSpeechCppStatus()
    }

    function openSettings() {
        if (!visible || activeTab === "diagnostics")
            activeTab = "models"
        flick.contentY = 0
        loadFromDisk()
        if (visibility === Window.Minimized)
            showNormal()
        visible = true
        raise()
        requestActivate()
    }

    function openPersonality() {
        activeTab = "personality"
        flick.contentY = 0
        loadFromDisk()
        if (visibility === Window.Minimized)
            showNormal()
        visible = true
        raise()
        requestActivate()
    }

    function openDiagnostics() {
        activeTab = "diagnostics"
        flick.contentY = 0
        loadFromDisk()
        if (visibility === Window.Minimized)
            showNormal()
        visible = true
        raise()
        requestActivate()
    }

    function runSelfDiagnosis() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.runDiagnosticsAsync === "function") {
            settingsBridge.runDiagnosticsAsync()
            return
        }
        const rep = settingsBridge.runDiagnostics()
        if (rep) {
            diagnosticOverall = rep.overall_status || "ok"
            diagnosticChecks = rep.checks || []
            diagnosticProblems = rep.recent_problems || []
        }
    }

    Connections {
        target: typeof presence !== "undefined" ? presence : null
        function onChanged() {
            if (!presence)
                return
            if (presence.mode && presence.mode !== root.lastSyncedPresenceMode) {
                root.lastSyncedPresenceMode = presence.mode
                if (presence.mode === "push_to_talk" || presence.mode === "wake_word" || presence.mode === "hands_free")
                    root.selectedMode = presence.mode
            }
            if (presence.controlMode && presence.controlMode !== root.lastSyncedPresenceControlMode) {
                root.lastSyncedPresenceControlMode = presence.controlMode
                const cmVals = ["background", "dry_run", "guide", "drive"]
                const cmIdx = cmVals.indexOf(String(presence.controlMode))
                if (cmIdx >= 0 && typeof controlModeBox !== "undefined" && controlModeBox)
                    controlModeBox.currentIndex = cmIdx
            }
            if (presence.personaId && presence.personaId !== root.lastSyncedPresencePersona) {
                root.lastSyncedPresencePersona = presence.personaId
                if (root.visible && presence.personaId !== root.selectedPersonaId) {
                    root.refreshPersonas()
                    if (typeof settingsBridge !== "undefined" && settingsBridge) {
                        const latest = settingsBridge.loadSettings()
                        if (latest)
                            root.applyDict(latest)
                    } else {
                        root.selectedPersonaId = presence.personaId
                    }
                }
            }
        }
    }

    Connections {
        target: typeof settingsBridge !== "undefined" ? settingsBridge : null
        function onDiagnosticsReady(rep) {
            if (rep) {
                root.diagnosticOverall = rep.overall_status || "ok"
                root.diagnosticChecks = rep.checks || []
                root.diagnosticProblems = rep.recent_problems || []
            }
        }
        function onModelsReady(models) {
            const prevChat = chatModelBox.editText
            const prevVision = visionModelBox.editText
            const prevGrounding = groundingModelBox.editText
            const prevVoice = voiceModelBox.editText
            root.installedModels = models || []
            chatModelBox.editText = prevChat
            visionModelBox.editText = prevVision
            groundingModelBox.editText = prevGrounding
            voiceModelBox.editText = prevVoice
            root.refreshSetupStatus()
        }
        function onVisionProbeReady(results) {
            root.probingVision = false
            root.visionSupport = results || ({})
            const keys = Object.keys(root.visionSupport)
            let okCount = 0
            for (const k of keys) {
                if (root.visionSupport[k]) okCount += 1
            }
            root.visionProbeStatus = keys.length > 0
                ? (okCount + " of " + keys.length + " model(s) support vision.")
                : "No installed Ollama models found to probe."
        }
        function onAudioDevicesReady(devices) {
            const ins = [{ "name": "", "label": "System Default Microphone" }]
            const outs = [{ "name": "", "label": "System Default Speaker" }]
            for (const d of (devices && devices.inputs ? devices.inputs : []))
                ins.push({ "name": d.name, "label": (d.description || d.name) + (d.is_default ? " (Default)" : "") })
            if (root.selectedAudioInput !== "" && !ins.some(i => i.name === root.selectedAudioInput))
                ins.push({ "name": root.selectedAudioInput, "label": root.selectedAudioInput + " (Disconnected)" })
            for (const d of (devices && devices.outputs ? devices.outputs : []))
                outs.push({ "name": d.name, "label": (d.description || d.name) + (d.is_default ? " (Default)" : "") })
            if (root.selectedAudioOutput !== "" && !outs.some(o => o.name === root.selectedAudioOutput))
                outs.push({ "name": root.selectedAudioOutput, "label": root.selectedAudioOutput + " (Disconnected)" })
            root.audioInputs = ins
            root.audioOutputs = outs
            root.syncAudioCombos()
        }
        function onSetupStatusReady(st) {
            if (st) {
                root.setupOllamaReachable = st.ollama_reachable !== false
                root.setupMissingModels = st.missing_models || []
                root.setupVramGb = Number(st.vram_gb || 0)
            }
        }
        function onMicTestReady(res) {
            root.micTesting = false
            if (res && res.ok) {
                root.micTestOk = true
                root.micTestText = "Microphone OK (RMS " + Number(res.rms || 0).toFixed(3) + ", " + (res.bytes_read || 0) + " bytes)"
            } else {
                root.micTestOk = false
                root.micTestText = (res && res.error) ? res.error : "No audio received from selected microphone"
            }
        }
        function onPullProgress(info) {
            if (!info)
                return
            root.pullPercent = Number(info.percent || 0)
            if (info.error) {
                root.pullingModel = ""
                root.pullStatusText = "Pull failed: " + info.error
            } else if (info.done) {
                root.pullingModel = ""
                root.pullStatusText = "Pulled " + (info.model || "model") + " successfully."
                root.refreshModels()
                root.runSelfDiagnosis()
                if (typeof presence !== "undefined" && presence)
                    presence.reloadConfig()
            } else {
                root.pullStatusText = (info.model || "") + ": " + (info.status || "downloading") + (root.pullPercent > 0 ? (" (" + root.pullPercent + "%)") : "")
            }
        }
        function onSpeechCppStatusReady(st) {
            if (!st)
                return
            root.speechCppReachable = Boolean(st.reachable)
            root.speechCppModels = st.models || []
            root.speechCppHint = st.hint || ""
            root.speechCppError = st.error || ""
        }
        function onVoiceTestReady(res) {
            root.voiceTesting = false
            if (res && res.ok) {
                root.voiceTestOk = true
                root.voiceTestText = "Voice OK (" + (res.backend || "voice") + " • First audio in " + Number(res.ttfa_ms || 0).toFixed(0) + " ms)"
            } else {
                root.voiceTestOk = false
                root.voiceTestText = "Voice test failed: " + ((res && res.error) ? res.error : "unknown error")
            }
        }
    }

    function syncAudioCombos() {
        let inIdx = 0
        for (let i = 0; i < audioInputs.length; i++) {
            if (audioInputs[i].name === selectedAudioInput) { inIdx = i; break }
        }
        audioInputBox.currentIndex = inIdx
        let outIdx = 0
        for (let i = 0; i < audioOutputs.length; i++) {
            if (audioOutputs[i].name === selectedAudioOutput) { outIdx = i; break }
        }
        audioOutputBox.currentIndex = outIdx
    }

    function refreshAudioDevices() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.listAudioDevicesAsync === "function")
            settingsBridge.listAudioDevicesAsync()
    }

    function testSelectedMicrophone() {
        if (typeof settingsBridge === "undefined" || !settingsBridge || micTesting)
            return
        micTesting = true
        micTestOk = true
        micTestText = "Listening for 0.6 s..."
        settingsBridge.testMicrophoneAsync(selectedAudioInput)
    }

    function refreshSpeechCppStatus() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.checkSpeechCppAsync === "function") {
            settingsBridge.checkSpeechCppAsync(
                speechUrlField.text.trim(),
                speechTtsModelField.text.trim(),
                speechAsrModelField.text.trim(),
                speechDenoiseSwitch.checked
            )
        }
    }

    function testSelectedVoice() {
        if (typeof settingsBridge === "undefined" || !settingsBridge || voiceTesting)
            return
        if (typeof settingsBridge.testVoiceAsync !== "function")
            return
        voiceTesting = true
        voiceTestOk = true
        voiceTestText = "Synthesizing sample..."
        settingsBridge.testVoiceAsync({
            "voice_backend": selectedVoiceBackend,
            "ollama_url": ollamaUrlField.text.trim(),
            "model": voiceModelBox.editText.trim(),
            "voice": voicePresetField.text.trim(),
            "speech_url": speechUrlField.text.trim(),
            "speech_tts_model": speechTtsModelField.text.trim(),
            "speech_voice": speechVoiceBox.editText.trim(),
            "speech_instructions": speechInstructionsField.text.trim(),
            "audio_output": selectedAudioOutput
        })
    }

    function formatEpochMs(ms) {
        const n = Number(ms || 0)
        if (!n || n <= 0)
            return ""
        const d = new Date(n)
        if (isNaN(d.getTime()))
            return ""
        const pad = function(v) { return v < 10 ? ("0" + v) : String(v) }
        return d.getFullYear() + "-" + pad(d.getMonth() + 1) + "-" + pad(d.getDate())
            + " " + pad(d.getHours()) + ":" + pad(d.getMinutes())
    }

    function refreshMemoryAndNotes() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.loadMemoryAndNotes === "function") {
            const data = settingsBridge.loadMemoryAndNotes()
            if (data) {
                savedMemories = data.memories || []
                savedNotes = data.notes || []
                recentTranscript = data.transcript || []
            }
        }
        if (typeof settingsBridge.loadMemoryHealth === "function") {
            const health = settingsBridge.loadMemoryHealth()
            if (health)
                memoryHealth = health
        }
    }

    function refreshSetupStatus() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.setupStatusAsync === "function") {
            settingsBridge.setupStatusAsync()
            return
        }
        if (typeof settingsBridge.setupStatus === "function") {
            const st = settingsBridge.setupStatus()
            if (st) {
                setupOllamaReachable = st.ollama_reachable !== false
                setupMissingModels = st.missing_models || []
                setupVramGb = Number(st.vram_gb || 0)
            }
        }
    }

    function clearProblemLog() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        settingsBridge.clearProblems()
        runSelfDiagnosis()
        statusError = false
        statusText = "Cleared diagnostics problem log"
    }

    function applyDict(cfg) {
        chatModelBox.editText = cfg.chat_model || ""
        visionModelBox.editText = cfg.vision_model || ""
        groundingModelBox.editText = cfg.grounding_model || ""
        voiceModelBox.editText = cfg.model || ""
        dynamicSwapSwitch.checked = Boolean(cfg.dynamic_swap)
        chatThinkSwitch.checked = Boolean(cfg.chat_think)
        autoMemorySwitch.checked = (cfg.auto_memory === undefined) ? true : Boolean(cfg.auto_memory)
        webSearchSwitch.checked = Boolean(cfg.web_search)
        searxngUrlField.text = cfg.searxng_url || ""
        ollamaUrlField.text = cfg.ollama_url || "http://127.0.0.1:11434"

        selectedMode = (cfg.mode === "hands_free" || cfg.mode === "wake_word") ? cfg.mode : "push_to_talk"
        if (typeof presence !== "undefined" && presence && presence.mode)
            lastSyncedPresenceMode = presence.mode
        aecSwitch.checked = Boolean(cfg.aec)
        selectedVoiceBackend = cfg.voice_backend === "speech_cpp" ? "speech_cpp" : "ollama"
        selectedPersonaId = String(cfg.persona || "autum").toLowerCase()
        if (typeof presence !== "undefined" && presence && presence.personaId)
            lastSyncedPresencePersona = presence.personaId
        personaAutoVoice = (cfg.persona_auto_voice === undefined) ? true : Boolean(cfg.persona_auto_voice)
        styleVerbosity = String(cfg.style_verbosity || "balanced").toLowerCase()
        styleWarmth = String(cfg.style_warmth || "balanced").toLowerCase()
        styleHumor = String(cfg.style_humor || "dry_wit").toLowerCase()
        styleDirectness = String(cfg.style_directness || "balanced").toLowerCase()
        styleCustomInstructions = (typeof cfg.style_custom_instructions === "string") ? cfg.style_custom_instructions : ""
        loadedAsrLanguage = (typeof cfg.speech_asr_language === "string") ? cfg.speech_asr_language : "en"
        voicePresetField.text = cfg.voice || "female-american-english"
        speechUrlField.text = cfg.speech_url || "http://127.0.0.1:8091"
        speechTtsModelField.text = cfg.speech_tts_model || "qwen3-tts-1.7b:q6_k"
        speechAsrModelField.text = cfg.speech_asr_model || "qwen3-asr-0.6b"
        speechVoiceBox.editText = cfg.speech_voice || "ryan"
        speechInstructionsField.text = (typeof cfg.speech_instructions === "string") ? cfg.speech_instructions : "Warm, deep, confident"
        speechDenoiseSwitch.checked = Boolean(cfg.speech_denoise)
        selectedAudioInput = cfg.audio_input || ""
        selectedAudioOutput = cfg.audio_output || ""
        syncAudioCombos()
        silenceSpin.value = Math.max(100, Math.min(5000, Number(cfg.silence_ms || 700)))
        instantSilenceSpin.value = Math.max(80, Math.min(2000, Number(cfg.instant_silence_ms || 260)))
        bargeInSpin.value = Math.max(64, Math.min(2000, Number(cfg.barge_in_ms || 256)))

        allowedDirsList = (cfg.allowed_read_dirs || []).slice()
        const integrations = cfg.enabled_integrations || []
        desktopIntegrationSwitch.checked = integrations.indexOf("linux_desktop") >= 0
        extraIntegrations = integrations.filter(i => i !== "linux_desktop")
        reversibleApprovalSwitch.checked = Boolean(cfg.require_reversible_approval)
        earlyAsrSwitch.checked = (cfg.early_asr === undefined) ? true : Boolean(cfg.early_asr)
        instantCommandsSwitch.checked = (cfg.instant_commands === undefined) ? true : Boolean(cfg.instant_commands)
        desktopControlSwitch.checked = (cfg.desktop_control === undefined) ? true : Boolean(cfg.desktop_control)
        remoteDesktopSwitch.checked = Boolean(cfg.remote_desktop_control)
        persistPortalSwitch.checked = Boolean(cfg.persist_portal_session)
        humanTakeoverSwitch.checked = (cfg.human_takeover_pause === undefined) ? true : Boolean(cfg.human_takeover_pause)
        if (typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.isOpenAtLogin === "function")
            openAtLoginSwitch.checked = Boolean(settingsBridge.isOpenAtLogin())
        const cmVals = ["background", "dry_run", "guide", "drive"]
        const cmIdx = cmVals.indexOf(String(cfg.control_mode || "background"))
        controlModeBox.currentIndex = cmIdx >= 0 ? cmIdx : 0
        const rawTimeout = Number(cfg.approval_timeout_s || 20)
        loadedApprovalTimeout = Math.max(2.0, Math.min(120.0, isNaN(rawTimeout) ? 20.0 : rawTimeout))
        loadedApprovalSpinValue = Math.max(2, Math.min(120, Math.round(loadedApprovalTimeout)))
        approvalTimeoutSpin.value = loadedApprovalSpinValue
        excludedWindowsField.text = (cfg.excluded_windows || []).join(", ")

        maxHistorySpin.value = Math.max(2, Math.min(200, Number(cfg.max_history || 20)))
        maxContextSpin.value = Math.max(500, Math.min(200000, Number(cfg.max_context_chars || 10000)))
        chatNumCtxSpin.value = Math.max(2048, Math.min(131072, Number(cfg.chat_num_ctx || 16384)))
        const lvl = String(cfg.log_level || "INFO").toUpperCase()
        const idx = logLevelBox.model.indexOf(lvl)
        logLevelBox.currentIndex = idx >= 0 ? idx : 1
        dataDirValue = cfg.data_dir || ""
    }

    function loadFromDisk() {
        statusText = ""
        statusError = false
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        const cfg = settingsBridge.loadSettings()
        applyDict(cfg)
        if (cfg && cfg._load_error) {
            statusError = true
            statusText = cfg._load_error
        }
        refreshModels()
        refreshPersonas()
        refreshAudioDevices()
        refreshMemoryAndNotes()
        refreshSetupStatus()
        if (selectedVoiceBackend === "speech_cpp")
            refreshSpeechCppStatus()
        runSelfDiagnosis()
    }

    function refreshModels() {
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        if (typeof settingsBridge.listOllamaModelsAsync === "function") {
            settingsBridge.listOllamaModelsAsync(ollamaUrlField.text)
            return
        }
        const prevChat = chatModelBox.editText
        const prevVision = visionModelBox.editText
        const prevGrounding = groundingModelBox.editText
        const prevVoice = voiceModelBox.editText
        installedModels = settingsBridge.listOllamaModels(ollamaUrlField.text)
        chatModelBox.editText = prevChat
        visionModelBox.editText = prevVision
        groundingModelBox.editText = prevGrounding
        voiceModelBox.editText = prevVoice
    }

    function addAllowedDir() {
        const cleaned = newDirField.text.trim()
        if (!cleaned)
            return
        if (allowedDirsList.indexOf(cleaned) < 0) {
            const copy = allowedDirsList.slice()
            copy.push(cleaned)
            allowedDirsList = copy
        }
        newDirField.text = ""
    }

    function removeAllowedDir(idx) {
        const copy = allowedDirsList.slice()
        copy.splice(idx, 1)
        allowedDirsList = copy
    }

    function saveSettings() {
        flick.forceActiveFocus()
        if (typeof settingsBridge === "undefined" || !settingsBridge)
            return
        const excluded = excludedWindowsField.text
            .split(",")
            .map(s => s.trim())
            .filter(s => s.length > 0)
        const integrations = desktopIntegrationSwitch.checked
            ? ["linux_desktop"].concat(extraIntegrations)
            : extraIntegrations.slice()
        const timeoutVal = (approvalTimeoutSpin.value === loadedApprovalSpinValue)
            ? loadedApprovalTimeout
            : approvalTimeoutSpin.value
        const payload = {
            "mode": selectedMode,
            "aec": aecSwitch.checked,
            "silence_ms": silenceSpin.value,
            "instant_silence_ms": instantSilenceSpin.value,
            "barge_in_ms": bargeInSpin.value,
            "max_history": maxHistorySpin.value,
            "max_context_chars": maxContextSpin.value,
            "ollama_url": ollamaUrlField.text.trim(),
            "model": voiceModelBox.editText.trim(),
            "chat_model": chatModelBox.editText.trim(),
            "vision_model": visionModelBox.editText.trim(),
            "grounding_model": groundingModelBox.editText.trim(),
            "dynamic_swap": dynamicSwapSwitch.checked,
            "chat_think": chatThinkSwitch.checked,
            "chat_num_ctx": chatNumCtxSpin.value,
            "auto_memory": autoMemorySwitch.checked,
            "web_search": webSearchSwitch.checked,
            "searxng_url": searxngUrlField.text.trim(),
            "voice": voicePresetField.text.trim(),
            "voice_backend": selectedVoiceBackend,
            "persona": selectedPersonaId,
            "persona_auto_voice": personaAutoVoice,
            "style_verbosity": styleVerbosity,
            "style_warmth": styleWarmth,
            "style_humor": styleHumor,
            "style_directness": styleDirectness,
            "style_custom_instructions": styleCustomInstructions.trim(),
            "speech_url": speechUrlField.text.trim(),
            "speech_tts_model": speechTtsModelField.text.trim(),
            "speech_asr_model": speechAsrModelField.text.trim(),
            "speech_asr_language": loadedAsrLanguage,
            "speech_voice": speechVoiceBox.editText.trim(),
            "speech_instructions": speechInstructionsField.text.trim(),
            "speech_denoise": speechDenoiseSwitch.checked,
            "audio_input": selectedAudioInput,
            "audio_output": selectedAudioOutput,
            "log_level": logLevelBox.currentText,
            "data_dir": dataDirValue,
            "allowed_read_dirs": allowedDirsList,
            "enabled_integrations": integrations,
            "excluded_windows": excluded,
            "require_reversible_approval": reversibleApprovalSwitch.checked,
            "approval_timeout_s": timeoutVal,
            "early_asr": earlyAsrSwitch.checked,
            "instant_commands": instantCommandsSwitch.checked,
            "desktop_control": desktopControlSwitch.checked,
            "remote_desktop_control": remoteDesktopSwitch.checked,
            "persist_portal_session": persistPortalSwitch.checked,
            "human_takeover_pause": humanTakeoverSwitch.checked,
            "control_mode": ["background", "dry_run", "guide", "drive"][Math.max(0, controlModeBox.currentIndex)] || "background"
        }
        const res = settingsBridge.saveAndApply(payload)
        if (res && res.ok) {
            statusError = false
            const needsRestart = res.restart_required || []
            if (res.applied_live === false) {
                statusText = "Saved to disk (runtime offline — takes effect on next start)"
            } else {
                statusText = needsRestart.length > 0
                    ? ("Saved & applied (restart Autum for " + needsRestart.join(", ") + ")")
                    : "Saved & applied live"
            }
            refreshModels()
            if (selectedVoiceBackend === "speech_cpp")
                refreshSpeechCppStatus()
            runSelfDiagnosis()
        } else {
            statusError = true
            statusText = (res && res.error) ? res.error : "Failed to save settings"
        }
    }

    component SectionCard: Rectangle {
        default property alias body: innerCol.data
        property string heading: ""
        property string subtitle: ""
        Layout.fillWidth: true
        implicitHeight: outerCol.implicitHeight + 32
        radius: 14
        color: root.bgCard
        border.width: 1
        border.color: root.borderSubtle

        ColumnLayout {
            id: outerCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 16
            spacing: 12

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                visible: heading !== ""
                Text {
                    text: heading
                    color: root.textPrimary
                    font.pixelSize: 15
                    font.weight: Font.DemiBold
                }
                Text {
                    visible: subtitle !== ""
                    text: subtitle
                    color: root.textSecondary
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
            }

            ColumnLayout {
                id: innerCol
                Layout.fillWidth: true
                spacing: 12
            }
        }
    }

    component StyledTextField: TextField {
        color: root.textPrimary
        placeholderTextColor: "#5c708a"
        font.pixelSize: 13
        leftPadding: 11
        rightPadding: 11
        topPadding: 8
        bottomPadding: 8
        selectByMouse: true
        background: Rectangle {
            radius: 8
            color: root.bgInput
            border.width: 1
            border.color: parent.activeFocus ? root.borderFocus : root.borderSubtle
        }
    }

    component StyledSwitch: Switch {
        id: sw
        implicitWidth: 44
        implicitHeight: 24
        indicator: Rectangle {
            implicitWidth: 44
            implicitHeight: 24
            radius: 12
            color: sw.checked ? "#2b6e88" : "#1c2536"
            border.width: 1
            border.color: sw.checked ? root.accentIce : root.borderSubtle
            Behavior on color { ColorAnimation { duration: 150 } }

            Rectangle {
                x: sw.checked ? parent.width - width - 3 : 3
                anchors.verticalCenter: parent.verticalCenter
                width: 18
                height: 18
                radius: 9
                color: sw.checked ? "#eaf6ff" : "#8ea3be"
                Behavior on x { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }
            }
        }
    }

    component StyledSpinBox: SpinBox {
        id: sb
        editable: true
        font.pixelSize: 13
        contentItem: TextInput {
            text: sb.textFromValue(sb.value, sb.locale)
            font: sb.font
            color: root.textPrimary
            horizontalAlignment: Qt.AlignHCenter
            verticalAlignment: Qt.AlignVCenter
            readOnly: !sb.editable
            validator: sb.validator
            selectByMouse: true
        }
        up.indicator: Rectangle {
            x: sb.width - width
            height: sb.height
            implicitWidth: 28
            radius: 7
            color: sb.up.pressed ? root.bgHover : "transparent"
            Text {
                anchors.centerIn: parent
                text: "+"
                color: root.textPrimary
                font.pixelSize: 14
            }
        }
        down.indicator: Rectangle {
            x: 0
            height: sb.height
            implicitWidth: 28
            radius: 7
            color: sb.down.pressed ? root.bgHover : "transparent"
            Text {
                anchors.centerIn: parent
                text: "−"
                color: root.textPrimary
                font.pixelSize: 14
            }
        }
        background: Rectangle {
            implicitWidth: 128
            implicitHeight: 34
            radius: 8
            color: root.bgInput
            border.width: 1
            border.color: sb.activeFocus ? root.borderFocus : root.borderSubtle
        }
    }

    component ModelPicker: ColumnLayout {
        id: picker
        property string label: ""
        property string hint: ""
        property bool visionOnly: false
        property alias editText: combo.editText
        Layout.fillWidth: true
        spacing: 4

        Text {
            text: picker.label
            color: root.textPrimary
            font.pixelSize: 13
            font.weight: Font.Medium
        }

        ComboBox {
            id: combo
            Layout.fillWidth: true
            editable: true
            model: root.installedModels
            textRole: "name"
            font.pixelSize: 13
            onActivated: (index) => {
                if (index >= 0 && index < root.installedModels.length)
                    combo.editText = root.installedModels[index].name
            }

            contentItem: TextInput {
                leftPadding: 11
                rightPadding: 30
                text: combo.editText
                font: combo.font
                color: root.textPrimary
                verticalAlignment: Text.AlignVCenter
                selectByMouse: true
                onTextEdited: combo.editText = text
            }

            indicator: Text {
                x: combo.width - width - 11
                anchors.verticalCenter: parent.verticalCenter
                text: "▾"
                color: root.textSecondary
                font.pixelSize: 13
            }

            background: Rectangle {
                implicitHeight: 36
                radius: 8
                color: root.bgInput
                border.width: 1
                border.color: combo.activeFocus || combo.popup.visible ? root.borderFocus : root.borderSubtle
            }

            delegate: ItemDelegate {
                required property var modelData
                required property int index
                width: combo.width
                height: 36
                highlighted: combo.highlightedIndex === index
                background: Rectangle {
                    color: parent.highlighted ? root.bgHover : "#101724"
                }
                contentItem: RowLayout {
                    spacing: 8
                    property bool visionChecked: picker.visionOnly && root.visionSupport && (modelData.name in root.visionSupport)
                    property bool unsupportedVision: visionChecked && !root.visionSupport[modelData.name]
                    opacity: unsupportedVision ? 0.45 : 1.0
                    Text {
                        text: modelData.name || ""
                        color: root.textPrimary
                        font.pixelSize: 13
                        elide: Text.ElideRight
                        Layout.fillWidth: true
                    }
                    Text {
                        text: (parent.visionChecked ? (parent.unsupportedVision ? "no vision • " : "vision • ") : "")
                              + (modelData.size_gb ? (modelData.size_gb + " GB") : "")
                              + (modelData.status ? (" • " + modelData.status) : "")
                        color: modelData.loaded ? root.accentGlow : root.textSecondary
                        font.pixelSize: 11
                    }
                }
            }

            popup: Popup {
                y: combo.height + 4
                width: combo.width
                implicitHeight: Math.min(240, contentItem.implicitHeight + 8)
                padding: 4
                background: Rectangle {
                    color: "#101724"
                    radius: 10
                    border.width: 1
                    border.color: root.borderSubtle
                }
                contentItem: ListView {
                    clip: true
                    implicitHeight: contentHeight
                    model: combo.delegateModel
                    currentIndex: combo.highlightedIndex
                }
            }
        }

        Text {
            visible: picker.hint !== ""
            text: picker.hint
            color: root.textSecondary
            font.pixelSize: 11
            wrapMode: Text.WordWrap
            Layout.fillWidth: true
        }
    }

    component NavTab: Button {
        id: navBtn
        property string tabId: ""
        property string iconGlyph: ""
        property string badgeText: ""
        property color badgeColor: root.accentIce
        property color badgeBg: "#172436"
        readonly property bool current: root.activeTab === navBtn.tabId
        Layout.fillWidth: true
        implicitHeight: 38
        leftPadding: 10
        rightPadding: 8
        topPadding: 0
        bottomPadding: 0
        hoverEnabled: true
        onClicked: root.selectTab(navBtn.tabId)

        background: Rectangle {
            radius: 9
            color: navBtn.current ? "#182437" : (navBtn.hovered ? "#131c2b" : "transparent")
            border.width: navBtn.current ? 1 : 0
            border.color: "#2a3f5e"

            Rectangle {
                visible: navBtn.current
                width: 3
                height: 18
                radius: 1.5
                anchors.left: parent.left
                anchors.leftMargin: 4
                anchors.verticalCenter: parent.verticalCenter
                color: root.accentIce
            }
        }

        contentItem: RowLayout {
            spacing: 8
            Item { width: 2 }
            Text {
                text: navBtn.iconGlyph
                color: navBtn.current ? root.accentIce : root.textSecondary
                font.pixelSize: 13
                verticalAlignment: Text.AlignVCenter
            }
            Text {
                Layout.fillWidth: true
                text: navBtn.text
                color: navBtn.current ? root.textPrimary : root.textSecondary
                font.pixelSize: 13
                font.weight: navBtn.current ? Font.DemiBold : Font.Normal
                elide: Text.ElideRight
                verticalAlignment: Text.AlignVCenter
            }
            Rectangle {
                visible: navBtn.badgeText !== ""
                radius: 8
                implicitHeight: 18
                implicitWidth: Math.max(20, badgeLbl.implicitWidth + 10)
                color: navBtn.badgeBg
                border.width: 1
                border.color: Qt.rgba(navBtn.badgeColor.r, navBtn.badgeColor.g, navBtn.badgeColor.b, 0.45)
                Text {
                    id: badgeLbl
                    anchors.centerIn: parent
                    text: navBtn.badgeText
                    color: navBtn.badgeColor
                    font.pixelSize: 10
                    font.weight: Font.DemiBold
                }
            }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        // Header
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: 70
            color: "#0f1521"
            Rectangle {
                anchors.bottom: parent.bottom
                anchors.left: parent.left
                anchors.right: parent.right
                height: 1
                color: root.borderSubtle
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 20
                anchors.rightMargin: 20
                spacing: 12

                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 2
                    RowLayout {
                        spacing: 8
                        Text {
                            text: "Autum Settings"
                            color: root.textPrimary
                            font.pixelSize: 19
                            font.weight: Font.DemiBold
                        }
                        Rectangle {
                            radius: 9
                            implicitHeight: 20
                            implicitWidth: verLabel.implicitWidth + 14
                            color: "#172233"
                            border.width: 1
                            border.color: root.borderSubtle
                            Text {
                                id: verLabel
                                anchors.centerIn: parent
                                text: "v" + ((typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.appVersion === "function") ? settingsBridge.appVersion() : "1.7.0")
                                color: root.accentIce
                                font.pixelSize: 11
                                font.weight: Font.Medium
                            }
                        }
                    }
                    Text {
                        text: "Model-agnostic local assistant — pick any Ollama models and apply live"
                        color: root.textSecondary
                        font.pixelSize: 12
                    }
                }

                Rectangle {
                    radius: 12
                    color: (presence && presence.connected) ? "#132931" : "#261820"
                    border.width: 1
                    border.color: (presence && presence.connected) ? "#2c6b78" : "#5e3340"
                    implicitHeight: 26
                    implicitWidth: liveLabel.implicitWidth + 20
                    Text {
                        id: liveLabel
                        anchors.centerIn: parent
                        text: (presence && presence.connected)
                              ? ("● Live • " + root.activePersonaName + " • " + (presence.mode === "hands_free"
                                                ? "Hands-Free"
                                                : (presence.mode === "wake_word" ? ("Wake Word (\"" + root.activePersonaName + "\")") : "Push-to-Talk")))
                              : "○ Runtime Offline"
                        color: (presence && presence.connected) ? root.accentGlow : root.dangerSoft
                        font.pixelSize: 11
                        font.weight: Font.Medium
                    }
                }
            }
        }

        // Two-Pane Body: Left Sidebar Navigation + Right Tab Content
        RowLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 0

            // Left Sidebar Navigation
            Rectangle {
                id: sidebarPane
                Layout.fillHeight: true
                implicitWidth: 240
                color: "#0e1420"

                Rectangle {
                    anchors.top: parent.top
                    anchors.bottom: parent.bottom
                    anchors.right: parent.right
                    width: 1
                    color: root.borderSubtle
                }

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 12
                    anchors.rightMargin: 13
                    anchors.topMargin: 14
                    anchors.bottomMargin: 14
                    spacing: 4

                    Text {
                        text: "CONFIGURATION"
                        color: "#5f7491"
                        font.pixelSize: 10
                        font.weight: Font.DemiBold
                        font.letterSpacing: 0.8
                        leftPadding: 10
                        bottomPadding: 2
                    }

                    NavTab {
                        tabId: "models"
                        iconGlyph: "◈"
                        text: "AI & Intelligence"
                        badgeText: root.setupMissingModels.length > 0 ? String(root.setupMissingModels.length) : ""
                        badgeColor: "#ebd39b"
                        badgeBg: "#332915"
                    }

                    NavTab {
                        tabId: "personality"
                        iconGlyph: "✧"
                        text: "Personality & Style"
                        badgeText: root.activePersonaName
                        badgeColor: root.activePersonaAccent
                        badgeBg: "#152336"
                    }

                    NavTab {
                        tabId: "voice"
                        iconGlyph: "◉"
                        text: "Voice & Audio"
                        badgeText: root.selectedVoiceBackend === "speech_cpp" ? "Vulkan" : "Ollama"
                        badgeColor: root.selectedVoiceBackend === "speech_cpp" ? root.accentGlow : root.textSecondary
                        badgeBg: root.selectedVoiceBackend === "speech_cpp" ? "#132c28" : "#151e2d"
                    }

                    NavTab {
                        tabId: "privacy"
                        iconGlyph: "⊡"
                        text: "Privacy & Desktop"
                        badgeText: root.allowedDirsList.length > 0 ? String(root.allowedDirsList.length) : ""
                        badgeColor: root.accentIce
                        badgeBg: "#152336"
                    }

                    NavTab {
                        tabId: "context"
                        iconGlyph: "⚙"
                        text: "Context & System"
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.topMargin: 8
                        Layout.bottomMargin: 6
                        height: 1
                        color: root.borderSubtle
                    }

                    Text {
                        text: "WORKSPACE & HEALTH"
                        color: "#5f7491"
                        font.pixelSize: 10
                        font.weight: Font.DemiBold
                        font.letterSpacing: 0.8
                        leftPadding: 10
                        bottomPadding: 2
                    }

                    NavTab {
                        tabId: "memory"
                        iconGlyph: "✦"
                        text: "Memory & History"
                        badgeText: root.savedMemories.length > 0 ? String(root.savedMemories.length) : ""
                        badgeColor: root.accentGlow
                        badgeBg: "#132c28"
                    }

                    NavTab {
                        tabId: "diagnostics"
                        iconGlyph: "✚"
                        text: "Self-Diagnosis"
                        badgeText: root.diagnosticOverall === "error"
                                   ? "ERR"
                                   : (root.diagnosticOverall === "warning"
                                      ? "WARN"
                                      : (root.diagnosticChecks.length > 0 ? "OK" : ""))
                        badgeColor: root.diagnosticOverall === "error"
                                    ? root.dangerSoft
                                    : (root.diagnosticOverall === "warning" ? "#ebd39b" : root.accentGlow)
                        badgeBg: root.diagnosticOverall === "error"
                                 ? "#381922"
                                 : (root.diagnosticOverall === "warning" ? "#332915" : "#132c28")
                    }

                    Item { Layout.fillHeight: true }
                }
            }

            // Scrollable Tab Content Pane
            Flickable {
                id: flick
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true
                contentWidth: width
                contentHeight: mainCol.implicitHeight + 36
                boundsBehavior: Flickable.StopAtBounds

                ScrollBar.vertical: ScrollBar {
                    policy: ScrollBar.AsNeeded
                    contentItem: Rectangle {
                        implicitWidth: 6
                        radius: 3
                        color: "#2c3d57"
                    }
                }

                ColumnLayout {
                    id: mainCol
                    width: flick.width - 40
                    x: 20
                    y: 18
                    spacing: 16

                    PersonalityTab {
                        id: personalityTab
                        visible: root.activeTab === "personality"
                        bgCard: root.bgCard
                        bgInput: root.bgInput
                        bgHover: root.bgHover
                        borderSubtle: root.borderSubtle
                        borderFocus: root.borderFocus
                        textPrimary: root.textPrimary
                        textSecondary: root.textSecondary
                        accentIce: root.accentIce
                        accentGlow: root.accentGlow
                        dangerSoft: root.dangerSoft
                        personas: root.personasList
                        orbStyles: root.orbStylesList
                        speechSpeakers: root.speechSpeakers
                        selectedPersonaId: root.selectedPersonaId
                        personaAutoVoice: root.personaAutoVoice
                        styleVerbosity: root.styleVerbosity
                        styleWarmth: root.styleWarmth
                        styleHumor: root.styleHumor
                        styleDirectness: root.styleDirectness
                        styleCustomInstructions: root.styleCustomInstructions
                        voiceTesting: root.voiceTesting
                        voiceTestText: root.voiceTestText
                        voiceTestOk: root.voiceTestOk

                        onPersonaSelected: (p) => {
                            if (!p || !p.id)
                                return
                            root.selectedPersonaId = p.id
                            root.styleVerbosity = p.default_verbosity || "balanced"
                            root.styleWarmth = p.default_warmth || "balanced"
                            root.styleHumor = p.default_humor || "dry_wit"
                            root.styleDirectness = p.default_directness || "balanced"
                            if (root.personaAutoVoice) {
                                if (p.speech_voice)
                                    speechVoiceBox.editText = p.speech_voice
                                if (typeof p.speech_instructions === "string")
                                    speechInstructionsField.text = p.speech_instructions
                                if (p.ollama_voice)
                                    voicePresetField.text = p.ollama_voice
                            }
                            root.statusError = false
                            root.statusText = "Selected " + p.name + " — click Save & Apply to switch live"
                        }
                        onStyleValueUpdated: (field, val) => {
                            if (field === "persona_auto_voice")
                                root.personaAutoVoice = Boolean(val)
                            else if (field === "style_verbosity")
                                root.styleVerbosity = String(val)
                            else if (field === "style_warmth")
                                root.styleWarmth = String(val)
                            else if (field === "style_humor")
                                root.styleHumor = String(val)
                            else if (field === "style_directness")
                                root.styleDirectness = String(val)
                            else if (field === "style_custom_instructions")
                                root.styleCustomInstructions = String(val)
                        }
                        onResetDialsRequested: (p) => {
                            if (!p)
                                return
                            root.styleVerbosity = p.default_verbosity || "balanced"
                            root.styleWarmth = p.default_warmth || "balanced"
                            root.styleHumor = p.default_humor || "dry_wit"
                            root.styleDirectness = p.default_directness || "balanced"
                        }
                        onPreviewVoiceRequested: (p) => {
                            if (typeof settingsBridge === "undefined" || !settingsBridge || typeof settingsBridge.testVoiceAsync !== "function")
                                return
                            root.voiceTesting = true
                            root.voiceTestText = "Synthesizing " + (p.name || "persona") + "'s voice..."
                            root.voiceTestOk = true
                            settingsBridge.testVoiceAsync({
                                "voice_backend": root.selectedVoiceBackend,
                                "audio_output": root.selectedAudioOutput,
                                "speech_url": speechUrlField.text.trim(),
                                "speech_tts_model": speechTtsModelField.text.trim(),
                                "speech_voice": p.speech_voice || speechVoiceBox.editText.trim(),
                                "speech_instructions": (typeof p.speech_instructions === "string") ? p.speech_instructions : speechInstructionsField.text.trim(),
                                "ollama_url": ollamaUrlField.text.trim(),
                                "model": voiceModelBox.editText.trim(),
                                "voice": p.ollama_voice || voicePresetField.text.trim(),
                                "sample_text": p.sample_line || ("Hey, I'm " + (p.name || "Autum") + ".")
                            })
                        }
                        onPersonasMutated: (selectId, statusMsg) => {
                            const prevId = root.selectedPersonaId
                            root.refreshPersonas()
                            if (selectId)
                                root.selectedPersonaId = selectId
                            if (root.selectedPersonaId !== prevId && root.activePersonaObj) {
                                root.styleVerbosity = root.activePersonaObj.default_verbosity || "balanced"
                                root.styleWarmth = root.activePersonaObj.default_warmth || "balanced"
                                root.styleHumor = root.activePersonaObj.default_humor || "dry_wit"
                                root.styleDirectness = root.activePersonaObj.default_directness || "balanced"
                            }
                            if (root.personaAutoVoice && root.activePersonaObj) {
                                if (root.activePersonaObj.speech_voice)
                                    speechVoiceBox.editText = root.activePersonaObj.speech_voice
                                if (typeof root.activePersonaObj.speech_instructions === "string")
                                    speechInstructionsField.text = root.activePersonaObj.speech_instructions
                                if (root.activePersonaObj.ollama_voice)
                                    voicePresetField.text = root.activePersonaObj.ollama_voice
                            }
                            root.statusError = false
                            root.statusText = statusMsg
                        }
                    }

                    // 0a. Ollama Offline Banner
                    SectionCard {
                        visible: root.activeTab === "models" && !root.setupOllamaReachable
                        heading: "Ollama Server Offline"
                        subtitle: "Cannot reach local Ollama at " + (ollamaUrlField.text.trim() || "http://127.0.0.1:11434") + ". Start Ollama (`systemctl start ollama` or `ollama serve`) and click Refresh."
                    }

                    // 0. First-Run / Missing Models Setup Banner
                    SectionCard {
                        visible: root.activeTab === "models" && root.setupOllamaReachable && (root.setupMissingModels.length > 0 || root.pullingModel !== "" || root.pullStatusText !== "")
                        heading: "Setup: Missing Local Models"
                    subtitle: (root.setupVramGb > 0 ? ("Detected " + root.setupVramGb.toFixed(1) + " GB GPU VRAM. ") : "") + "Pull any missing Ollama model with one click below."

                    Repeater {
                        model: root.setupMissingModels
                        delegate: Rectangle {
                            required property string modelData
                            Layout.fillWidth: true
                            implicitHeight: 38
                            radius: 8
                            color: root.bgInput
                            border.width: 1
                            border.color: "#4d3c28"

                            RowLayout {
                                anchors.fill: parent
                                anchors.leftMargin: 10
                                anchors.rightMargin: 8
                                spacing: 8
                                Text {
                                    Layout.fillWidth: true
                                    text: modelData + " (not installed)"
                                    color: "#ebd39b"
                                    font.pixelSize: 12
                                    elide: Text.ElideMiddle
                                }
                                Button {
                                    text: root.pullingModel === modelData ? "Pulling..." : "Pull Model"
                                    enabled: root.pullingModel === ""
                                    onClicked: {
                                        root.pullingModel = modelData
                                        root.pullPercent = 0
                                        root.pullStatusText = "Starting pull for " + modelData + "..."
                                        settingsBridge.pullModelAsync(modelData, ollamaUrlField.text)
                                    }
                                    contentItem: Text {
                                        text: parent.text
                                        color: parent.enabled ? "#0b0f17" : root.textSecondary
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                    background: Rectangle {
                                        implicitHeight: 28
                                        implicitWidth: 94
                                        radius: 7
                                        color: parent.enabled ? root.accentIce : root.bgHover
                                    }
                                }
                            }
                        }
                    }

                    Text {
                        visible: root.pullStatusText !== ""
                        text: root.pullStatusText
                        color: root.pullStatusText.indexOf("failed") >= 0 ? root.dangerSoft : root.accentGlow
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                    }
                }

                // 1. AI Models & Intelligence
                SectionCard {
                    visible: root.activeTab === "models"
                    heading: "AI Models & Intelligence"
                    subtitle: "Pick any local Ollama models for Brain and Vision, and configure reasoning, autonomous memory, and opt-in web grounding."

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text {
                            Layout.fillWidth: true
                            color: root.installedModels.length > 0 ? root.accentGlow : root.dangerSoft
                            font.pixelSize: 12
                            wrapMode: Text.WordWrap
                            text: {
                                if (root.installedModels.length === 0)
                                    return "No Ollama models detected at " + ollamaUrlField.text
                                const loaded = root.installedModels
                                    .filter(m => m.loaded)
                                    .map(m => m.name + " (" + m.status + ")")
                                return root.installedModels.length + " local models found"
                                       + (loaded.length > 0 ? "  •  In VRAM: " + loaded.join(", ") : "")
                            }
                        }
                        Button {
                            text: "Refresh Models"
                            onClicked: root.refreshModels()
                            contentItem: Text {
                                text: parent.text
                                color: root.accentIce
                                font.pixelSize: 12
                                font.weight: Font.Medium
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                            background: Rectangle {
                                implicitHeight: 30
                                implicitWidth: 116
                                radius: 8
                                color: parent.hovered ? root.bgHover : root.bgInput
                                border.width: 1
                                border.color: root.borderSubtle
                            }
                        }
                    }

                    ModelPicker {
                        id: chatModelBox
                        label: "Brain / Chat Model"
                        hint: "Main reasoning, conversation, memory, and tool calling (tested with gemma4:12b, qwen3:8b, lfm3-omni:2b)."
                    }

                    ModelPicker {
                        id: visionModelBox
                        visionOnly: true
                        label: "Vision Model"
                        hint: "Used when looking at your screen, windows, or images (tested with qwen3-vl:8b, gemma4:12b)."
                    }

                    ModelPicker {
                        id: groundingModelBox
                        visionOnly: true
                        label: "Fast Grounding Model (Optional)"
                        hint: "Used by ScreenAgent for pointing and clicking (~4× faster with qwen3-vl:2b-instruct). Leave blank to use Vision Model."
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        Button {
                            id: probeVisionBtn
                            enabled: !root.probingVision
                            text: root.probingVision ? "Probing…" : "Probe Vision Models"
                            font.pixelSize: 12
                            onClicked: {
                                if (typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.probeVisionModelsAsync === "function") {
                                    root.probingVision = true
                                    root.visionProbeStatus = "Checking local Ollama models…"
                                    settingsBridge.probeVisionModelsAsync(ollamaUrlField.text)
                                }
                            }
                            background: Rectangle {
                                implicitHeight: 30
                                implicitWidth: probeVisionLbl.implicitWidth + 22
                                radius: 7
                                color: probeVisionBtn.hovered ? root.bgHover : root.bgInput
                                border.color: root.borderSubtle
                                border.width: 1
                            }
                            contentItem: Text {
                                id: probeVisionLbl
                                text: probeVisionBtn.text
                                font: probeVisionBtn.font
                                color: root.textPrimary
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                        }
                        Text {
                            text: root.visionProbeStatus
                            color: root.textSecondary
                            font.pixelSize: 11
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }
                    }

                    ModelPicker {
                        id: voiceModelBox
                        visible: root.selectedVoiceBackend !== "speech_cpp"
                        label: "Voice / Speech Model (Ollama)"
                        hint: "Handles speech-to-text and natural voice synthesis when Voice Engine is set to Ollama (tested with lfm3-omni:2b)."
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Dynamic VRAM Swap"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Unload Brain when Vision runs (and vice versa) so 16 GB GPUs keep models 100% in VRAM."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: dynamicSwapSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Model Thinking Mode"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Enable internal chain-of-thought reasoning on supporting chat models (slower, deeper answers)."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: chatThinkSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Autonomous Memory Consolidation"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Automatically extract and save durable user profile, setup, and preference facts in the background."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: autoMemorySwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Web Search Grounding (Opt-In)"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Allow Autum to search DuckDuckGo/Wikipedia (or SearXNG) when asked about unfamiliar or recent topics."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: webSearchSwitch }
                    }

                    ColumnLayout {
                        visible: webSearchSwitch.checked
                        Layout.fillWidth: true
                        spacing: 4
                        Text { text: "Custom SearXNG URL (optional — leave blank for DuckDuckGo/Wikipedia)"; color: root.textPrimary; font.pixelSize: 12 }
                        StyledTextField {
                            id: searxngUrlField
                            Layout.fillWidth: true
                            placeholderText: "http://127.0.0.1:8888"
                        }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Text { text: "Ollama Server URL (localhost only)"; color: root.textPrimary; font.pixelSize: 13 }
                        StyledTextField {
                            id: ollamaUrlField
                            Layout.fillWidth: true
                            placeholderText: "http://127.0.0.1:11434"
                        }
                    }
                }

                // 2. Listening & Voice
                SectionCard {
                    visible: root.activeTab === "voice"
                    heading: "Listening & Voice"
                    subtitle: "Choose Push-to-Talk (hold orb with mouse), Wake Word (only responds when you say '" + root.activePersonaName + "'), or full Hands-Free."

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        Text {
                            text: "Listening Mode"
                            color: root.textPrimary
                            font.pixelSize: 13
                            Layout.fillWidth: true
                        }
                        Row {
                            spacing: 6
                            Repeater {
                                model: [
                                    { "id": "push_to_talk", "label": "Push-to-Talk" },
                                    { "id": "wake_word", "label": "Wake (\"" + root.activePersonaName + "\")" },
                                    { "id": "hands_free", "label": "Hands-Free" }
                                ]
                                delegate: Button {
                                    required property var modelData
                                    readonly property bool active: root.selectedMode === modelData.id
                                    text: modelData.label
                                    onClicked: root.selectedMode = modelData.id
                                    contentItem: Text {
                                        text: parent.text
                                        color: parent.active ? "#0b0f17" : root.textPrimary
                                        font.pixelSize: 12
                                        font.weight: parent.active ? Font.DemiBold : Font.Normal
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                    background: Rectangle {
                                        implicitHeight: 32
                                        implicitWidth: 110
                                        radius: 8
                                        color: parent.active ? root.accentIce : (parent.hovered ? root.bgHover : root.bgInput)
                                        border.width: 1
                                        border.color: parent.active ? root.accentIce : root.borderSubtle
                                    }
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "PipeWire Echo Cancellation (AEC)"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Filter speaker playback out of your microphone during Hands-Free sessions."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: aecSwitch }
                    }

                    // Modular Voice Engine Selector (Ollama vs independent speech.cpp)
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        Text {
                            text: "Voice Engine"
                            color: root.textPrimary
                            font.pixelSize: 13
                            Layout.fillWidth: true
                        }
                        Row {
                            spacing: 6
                            Repeater {
                                model: [
                                    { "id": "ollama", "label": "Ollama (Built-in)" },
                                    { "id": "speech_cpp", "label": "speech.cpp (Vulkan)" }
                                ]
                                delegate: Button {
                                    required property var modelData
                                    readonly property bool active: root.selectedVoiceBackend === modelData.id
                                    text: modelData.label
                                    onClicked: {
                                        root.selectedVoiceBackend = modelData.id
                                        if (modelData.id === "speech_cpp")
                                            root.refreshSpeechCppStatus()
                                    }
                                    contentItem: Text {
                                        text: parent.text
                                        color: parent.active ? "#0b0f17" : root.textPrimary
                                        font.pixelSize: 12
                                        font.weight: parent.active ? Font.DemiBold : Font.Normal
                                        horizontalAlignment: Text.AlignHCenter
                                        verticalAlignment: Text.AlignVCenter
                                    }
                                    background: Rectangle {
                                        implicitHeight: 32
                                        implicitWidth: 146
                                        radius: 8
                                        color: parent.active ? root.accentIce : (parent.hovered ? root.bgHover : root.bgInput)
                                        border.width: 1
                                        border.color: parent.active ? root.accentIce : root.borderSubtle
                                    }
                                }
                            }
                        }
                    }

                    ColumnLayout {
                        visible: root.selectedVoiceBackend === "ollama"
                        Layout.fillWidth: true
                        spacing: 4
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "Voice Preset (Ollama)"; color: root.textPrimary; font.pixelSize: 13; Layout.fillWidth: true }
                            Button {
                                text: root.voiceTesting ? "Playing..." : "Test Voice"
                                enabled: !root.voiceTesting
                                onClicked: root.testSelectedVoice()
                                contentItem: Text { text: parent.text; color: root.accentIce; font.pixelSize: 11; font.weight: Font.Medium; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                                background: Rectangle { implicitHeight: 26; implicitWidth: 82; radius: 7; color: parent.hovered ? root.bgHover : root.bgInput; border.width: 1; border.color: root.borderSubtle }
                            }
                        }
                        StyledTextField {
                            id: voicePresetField
                            Layout.fillWidth: true
                            placeholderText: "female-american-english"
                        }
                    }

                    ColumnLayout {
                        visible: root.selectedVoiceBackend === "speech_cpp"
                        Layout.fillWidth: true
                        spacing: 10

                        Rectangle {
                            Layout.fillWidth: true
                            implicitHeight: scStatusCol.implicitHeight + 16
                            radius: 8
                            color: root.bgInput
                            border.width: 1
                            border.color: root.speechCppReachable ? "#2c6b78" : "#5c4d26"

                            ColumnLayout {
                                id: scStatusCol
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.top: parent.top
                                anchors.margins: 8
                                spacing: 4

                                RowLayout {
                                    Layout.fillWidth: true
                                    Text {
                                        Layout.fillWidth: true
                                        text: root.speechCppReachable
                                              ? ("● speech.cpp connected • " + (root.speechCppModels.length > 0 ? root.speechCppModels.join(", ") : "no models loaded"))
                                              : "○ speech.cpp server offline (independently managed)"
                                        color: root.speechCppReachable ? root.accentGlow : "#ebd39b"
                                        font.pixelSize: 12
                                        font.weight: Font.Medium
                                        elide: Text.ElideRight
                                    }
                                    Button {
                                        text: "Check Server"
                                        onClicked: root.refreshSpeechCppStatus()
                                        contentItem: Text { text: parent.text; color: root.accentIce; font.pixelSize: 11; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                                        background: Rectangle { implicitHeight: 24; implicitWidth: 92; radius: 6; color: parent.hovered ? root.bgHover : "#131c2b"; border.width: 1; border.color: root.borderSubtle }
                                    }
                                }

                                TextEdit {
                                    visible: !root.speechCppReachable && root.speechCppHint !== ""
                                    Layout.fillWidth: true
                                    readOnly: true
                                    selectByMouse: true
                                    text: root.speechCppHint
                                    color: root.textSecondary
                                    font.pixelSize: 11
                                    font.family: "monospace"
                                    wrapMode: TextEdit.Wrap
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                RowLayout {
                                    Layout.fillWidth: true
                                    Text { text: "Speaker (speech.cpp)"; color: root.textPrimary; font.pixelSize: 13; Layout.fillWidth: true }
                                    Button {
                                        text: root.voiceTesting ? "Playing..." : "Test Voice"
                                        enabled: !root.voiceTesting
                                        onClicked: root.testSelectedVoice()
                                        contentItem: Text { text: parent.text; color: root.accentIce; font.pixelSize: 11; font.weight: Font.Medium; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                                        background: Rectangle { implicitHeight: 26; implicitWidth: 82; radius: 7; color: parent.hovered ? root.bgHover : root.bgInput; border.width: 1; border.color: root.borderSubtle }
                                    }
                                }
                                ComboBox {
                                    id: speechVoiceBox
                                    Layout.fillWidth: true
                                    editable: true
                                    model: root.speechSpeakers
                                    font.pixelSize: 13
                                    onActivated: (idx) => {
                                        if (idx >= 0 && idx < root.speechSpeakers.length)
                                            speechVoiceBox.editText = root.speechSpeakers[idx]
                                    }
                                    contentItem: TextInput {
                                        leftPadding: 11
                                        rightPadding: 28
                                        text: speechVoiceBox.editText
                                        font: speechVoiceBox.font
                                        color: root.textPrimary
                                        verticalAlignment: Text.AlignVCenter
                                        selectByMouse: true
                                        onTextEdited: speechVoiceBox.editText = text
                                    }
                                    indicator: Text {
                                        x: speechVoiceBox.width - width - 11
                                        anchors.verticalCenter: parent.verticalCenter
                                        text: "▾"
                                        color: root.textSecondary
                                        font.pixelSize: 13
                                    }
                                    background: Rectangle {
                                        implicitHeight: 34
                                        radius: 8
                                        color: root.bgInput
                                        border.width: 1
                                        border.color: speechVoiceBox.activeFocus ? root.borderFocus : root.borderSubtle
                                    }
                                    popup: Popup {
                                        y: speechVoiceBox.height + 2
                                        width: speechVoiceBox.width
                                        implicitHeight: Math.min(220, contentItem.implicitHeight + 8)
                                        padding: 4
                                        background: Rectangle { color: "#101724"; radius: 8; border.width: 1; border.color: root.borderSubtle }
                                        contentItem: ListView {
                                            clip: true
                                            implicitHeight: contentHeight
                                            model: speechVoiceBox.popup.visible ? speechVoiceBox.delegateModel : null
                                        }
                                    }
                                    delegate: ItemDelegate {
                                        required property string modelData
                                        required property int index
                                        width: speechVoiceBox.width - 8
                                        implicitHeight: 30
                                        highlighted: speechVoiceBox.highlightedIndex === index
                                        contentItem: Text { text: modelData; color: root.textPrimary; font.pixelSize: 12; verticalAlignment: Text.AlignVCenter }
                                        background: Rectangle { radius: 6; color: parent.highlighted ? root.bgHover : "transparent" }
                                    }
                                }
                            }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Speaking Style Instructions (Qwen3-TTS 1.7B)"; color: root.textPrimary; font.pixelSize: 13 }
                            StyledTextField {
                                id: speechInstructionsField
                                Layout.fillWidth: true
                                placeholderText: "Warm, deep, confident"
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 12
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Text { text: "TTS Model"; color: root.textPrimary; font.pixelSize: 12 }
                                StyledTextField {
                                    id: speechTtsModelField
                                    Layout.fillWidth: true
                                    placeholderText: "qwen3-tts-1.7b:q6_k"
                                    onEditingFinished: root.refreshSpeechCppStatus()
                                }
                            }
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 4
                                Text { text: "ASR Model"; color: root.textPrimary; font.pixelSize: 12 }
                                StyledTextField {
                                    id: speechAsrModelField
                                    Layout.fillWidth: true
                                    placeholderText: "qwen3-asr-0.6b"
                                    onEditingFinished: root.refreshSpeechCppStatus()
                                }
                            }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "speech.cpp Server URL (localhost only)"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledTextField {
                                id: speechUrlField
                                Layout.fillWidth: true
                                placeholderText: "http://127.0.0.1:8091"
                                onEditingFinished: root.refreshSpeechCppStatus()
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 2
                                Text { text: "Neural Mic Denoising (RE-USE)"; color: root.textPrimary; font.pixelSize: 13 }
                                Text {
                                    text: "Requires `re-use` loaded in `speech serve`; cleans room noise before transcription."
                                    color: root.textSecondary
                                    font.pixelSize: 11
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }
                            }
                            StyledSwitch {
                                id: speechDenoiseSwitch
                                onToggled: root.refreshSpeechCppStatus()
                            }
                        }
                    }

                    Text {
                        visible: root.voiceTestText !== ""
                        text: root.voiceTestText
                        color: root.voiceTestOk ? root.accentGlow : root.dangerSoft
                        font.pixelSize: 11
                        wrapMode: Text.WordWrap
                        Layout.fillWidth: true
                    }

                    // PipeWire Microphone & Speaker Pickers + Live Mic Test
                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        RowLayout {
                            Layout.fillWidth: true
                            Text { text: "Microphone (PipeWire Input)"; color: root.textPrimary; font.pixelSize: 13; Layout.fillWidth: true }
                            Button {
                                text: root.micTesting ? "Testing..." : "Test Mic"
                                enabled: !root.micTesting
                                onClicked: root.testSelectedMicrophone()
                                contentItem: Text {
                                    text: parent.text
                                    color: root.accentIce
                                    font.pixelSize: 11
                                    font.weight: Font.Medium
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                                background: Rectangle {
                                    implicitHeight: 26
                                    implicitWidth: 78
                                    radius: 7
                                    color: parent.hovered ? root.bgHover : root.bgInput
                                    border.width: 1
                                    border.color: root.borderSubtle
                                }
                            }
                            Button {
                                text: "Refresh"
                                onClicked: root.refreshAudioDevices()
                                contentItem: Text {
                                    text: parent.text
                                    color: root.textSecondary
                                    font.pixelSize: 11
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                                background: Rectangle {
                                    implicitHeight: 26
                                    implicitWidth: 68
                                    radius: 7
                                    color: parent.hovered ? root.bgHover : root.bgInput
                                    border.width: 1
                                    border.color: root.borderSubtle
                                }
                            }
                        }

                        ComboBox {
                            id: audioInputBox
                            Layout.fillWidth: true
                            implicitHeight: 34
                            model: root.audioInputs
                            textRole: "label"
                            onActivated: (idx) => {
                                if (idx >= 0 && idx < root.audioInputs.length)
                                    root.selectedAudioInput = root.audioInputs[idx].name
                            }
                            contentItem: Text {
                                leftPadding: 10
                                rightPadding: 28
                                text: audioInputBox.displayText || "System Default Microphone"
                                color: root.textPrimary
                                font.pixelSize: 12
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                            }
                            background: Rectangle {
                                radius: 8
                                color: root.bgInput
                                border.width: 1
                                border.color: audioInputBox.activeFocus ? root.borderFocus : root.borderSubtle
                            }
                            popup: Popup {
                                y: audioInputBox.height + 2
                                width: audioInputBox.width
                                implicitHeight: Math.min(220, contentItem.implicitHeight + 8)
                                padding: 4
                                background: Rectangle { color: "#101724"; radius: 8; border.width: 1; border.color: root.borderSubtle }
                                contentItem: ListView {
                                    clip: true
                                    implicitHeight: contentHeight
                                    model: audioInputBox.popup.visible ? audioInputBox.delegateModel : null
                                }
                            }
                            delegate: ItemDelegate {
                                width: audioInputBox.width - 8
                                implicitHeight: 30
                                highlighted: audioInputBox.highlightedIndex === index
                                contentItem: Text {
                                    text: modelData.label
                                    color: root.textPrimary
                                    font.pixelSize: 12
                                    verticalAlignment: Text.AlignVCenter
                                    elide: Text.ElideRight
                                }
                                background: Rectangle { radius: 6; color: parent.highlighted ? root.bgHover : "transparent" }
                            }
                        }

                        Text {
                            visible: root.micTestText !== ""
                            text: root.micTestText
                            color: root.micTestOk ? root.accentGlow : root.dangerSoft
                            font.pixelSize: 11
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }

                        Text { text: "Speaker (PipeWire Output)"; color: root.textPrimary; font.pixelSize: 13; Layout.topMargin: 4 }
                        ComboBox {
                            id: audioOutputBox
                            Layout.fillWidth: true
                            implicitHeight: 34
                            model: root.audioOutputs
                            textRole: "label"
                            onActivated: (idx) => {
                                if (idx >= 0 && idx < root.audioOutputs.length)
                                    root.selectedAudioOutput = root.audioOutputs[idx].name
                            }
                            contentItem: Text {
                                leftPadding: 10
                                rightPadding: 28
                                text: audioOutputBox.displayText || "System Default Speaker"
                                color: root.textPrimary
                                font.pixelSize: 12
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                            }
                            background: Rectangle {
                                radius: 8
                                color: root.bgInput
                                border.width: 1
                                border.color: audioOutputBox.activeFocus ? root.borderFocus : root.borderSubtle
                            }
                            popup: Popup {
                                y: audioOutputBox.height + 2
                                width: audioOutputBox.width
                                implicitHeight: Math.min(220, contentItem.implicitHeight + 8)
                                padding: 4
                                background: Rectangle { color: "#101724"; radius: 8; border.width: 1; border.color: root.borderSubtle }
                                contentItem: ListView {
                                    clip: true
                                    implicitHeight: contentHeight
                                    model: audioOutputBox.popup.visible ? audioOutputBox.delegateModel : null
                                }
                            }
                            delegate: ItemDelegate {
                                width: audioOutputBox.width - 8
                                implicitHeight: 30
                                highlighted: audioOutputBox.highlightedIndex === index
                                contentItem: Text {
                                    text: modelData.label
                                    color: root.textPrimary
                                    font.pixelSize: 12
                                    verticalAlignment: Text.AlignVCenter
                                    elide: Text.ElideRight
                                }
                                background: Rectangle { radius: 6; color: parent.highlighted ? root.bgHover : "transparent" }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "End-of-turn Silence (ms)"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledSpinBox { id: silenceSpin; from: 100; to: 5000; stepSize: 50; Layout.fillWidth: true }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Instant Command Pause (ms)"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledSpinBox { id: instantSilenceSpin; from: 80; to: 2000; stepSize: 20; Layout.fillWidth: true }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Barge-in Onset (ms)"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledSpinBox { id: bargeInSpin; from: 64; to: 2000; stepSize: 32; Layout.fillWidth: true }
                        }
                    }
                }

                // 3. Privacy, Folders & Desktop
                SectionCard {
                    visible: root.activeTab === "privacy"
                    heading: "Privacy, Folders & Desktop"
                    subtitle: "Control which folders Autum can read, desktop Eyes & Hands permissions, and approval prompts."

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 6
                        Text { text: "Allowed Read Folders"; color: root.textPrimary; font.pixelSize: 13 }
                        Text {
                            text: root.allowedDirsList.length === 0
                                  ? "None configured (fail-closed: Autum cannot read local files until you add a folder)."
                                  : "Autum may read documents, images, and folders inside these paths:"
                            color: root.textSecondary
                            font.pixelSize: 11
                            wrapMode: Text.WordWrap
                            Layout.fillWidth: true
                        }

                        Repeater {
                            model: root.allowedDirsList
                            delegate: Rectangle {
                                required property string modelData
                                required property int index
                                Layout.fillWidth: true
                                implicitHeight: 32
                                radius: 8
                                color: root.bgInput
                                border.width: 1
                                border.color: root.borderSubtle

                                RowLayout {
                                    anchors.fill: parent
                                    anchors.leftMargin: 10
                                    anchors.rightMargin: 6
                                    Text {
                                        text: modelData
                                        color: root.textPrimary
                                        font.pixelSize: 12
                                        elide: Text.ElideMiddle
                                        Layout.fillWidth: true
                                    }
                                    Button {
                                        text: "×"
                                        onClicked: root.removeAllowedDir(index)
                                        contentItem: Text {
                                            text: "×"
                                            color: root.dangerSoft
                                            font.pixelSize: 15
                                            horizontalAlignment: Text.AlignHCenter
                                            verticalAlignment: Text.AlignVCenter
                                        }
                                        background: Rectangle {
                                            implicitWidth: 24
                                            implicitHeight: 24
                                            radius: 6
                                            color: parent.hovered ? "#2a1b24" : "transparent"
                                        }
                                    }
                                }
                            }
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 8
                            StyledTextField {
                                id: newDirField
                                Layout.fillWidth: true
                                placeholderText: "/home/you/Documents"
                                onAccepted: root.addAllowedDir()
                            }
                            Button {
                                text: "Add Folder"
                                onClicked: root.addAllowedDir()
                                contentItem: Text {
                                    text: parent.text
                                    color: root.textPrimary
                                    font.pixelSize: 12
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                                background: Rectangle {
                                    implicitHeight: 34
                                    implicitWidth: 94
                                    radius: 8
                                    color: parent.hovered ? root.bgHover : root.bgInput
                                    border.width: 1
                                    border.color: root.borderSubtle
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Linux Desktop Integration (Eyes & Hands)"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Allow screen/window inspection and window/app management (restart required to toggle plugin registration)."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: desktopIntegrationSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Require Approval for Reversible Actions"; color: root.textPrimary; font.pixelSize: 13 }
                            Text {
                                text: "Destructive actions always require approval. Turn this on to also confirm opening apps or moving windows."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: reversibleApprovalSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Early Speculative ASR"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Start local speech recognition during trailing pauses before you release Talk or VAD silence finishes."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: earlyAsrSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Instant Commands (1 ms Fast Path)"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Execute simple time, timer, volume, media, window focus, and app launch requests immediately without waiting on the LLM."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: instantCommandsSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Background UI Control & Guide Overlay (AT-SPI)"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Allow inspecting/pressing accessible Linux UI elements in the background (with password-field blocks and risky-action approvals) and drawing click-through Guide highlights."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: desktopControlSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Wayland RemoteDesktop Drive Control (Opt-in)"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Off by default. Allow raw mouse clicks and keystrokes via the XDG RemoteDesktop portal (always requires explicit approval)."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: remoteDesktopSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Remember RemoteDesktop Session"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Request a portal restore token (persist_mode=2) so compositors skip repeat permission dialogs."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: persistPortalSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Pause Drive on Mouse / Key Input"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Automatically stop ScreenAgent Drive mode if you move the mouse or press a key (where supported)."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch { id: humanTakeoverSwitch }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Open at Login"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Start Autum automatically when you sign in (uses autum.service or XDG autostart)."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        StyledSwitch {
                            id: openAtLoginSwitch
                            onToggled: {
                                if (typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.setOpenAtLogin === "function") {
                                    const res = settingsBridge.setOpenAtLogin(checked)
                                    if (!res || !res.ok) {
                                        checked = !checked
                                        root.statusError = true
                                        root.statusText = (res && res.error) ? res.error : "Failed to update Open at Login."
                                    } else {
                                        root.statusError = false
                                        root.statusText = checked ? "Autum will start at login." : "Disabled start at login."
                                    }
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text { text: "Default Screen Control Mode"; color: root.textPrimary; font.pixelSize: 13; font.weight: Font.Medium }
                            Text {
                                text: "Background acts via AT-SPI without moving your mouse; Dry-run previews targets; Guide draws only; Drive uses mouse/keys."
                                color: root.textSecondary
                                font.pixelSize: 11
                                wrapMode: Text.WordWrap
                                Layout.fillWidth: true
                            }
                        }
                        ComboBox {
                            id: controlModeBox
                            model: ["Background (AT-SPI)", "Dry-run (Preview)", "Guide (Draw Only)", "Drive (Mouse / Keys)"]
                            Layout.preferredWidth: 205
                            font.pixelSize: 13
                            contentItem: Text {
                                leftPadding: 11
                                rightPadding: 26
                                text: controlModeBox.displayText
                                font: controlModeBox.font
                                color: root.textPrimary
                                verticalAlignment: Text.AlignVCenter
                                elide: Text.ElideRight
                            }
                            indicator: Text {
                                x: controlModeBox.width - width - 10
                                anchors.verticalCenter: parent.verticalCenter
                                text: "▾"
                                color: root.textSecondary
                                font.pixelSize: 12
                            }
                            background: Rectangle {
                                implicitHeight: 34
                                radius: 8
                                color: root.bgInput
                                border.color: controlModeBox.activeFocus ? root.borderFocus : root.borderSubtle
                                border.width: 1
                            }
                            delegate: ItemDelegate {
                                required property string modelData
                                required property int index
                                width: controlModeBox.width
                                highlighted: controlModeBox.highlightedIndex === index
                                background: Rectangle {
                                    color: parent.highlighted ? root.bgHover : "#101724"
                                }
                                contentItem: Text {
                                    text: modelData
                                    color: root.textPrimary
                                    font.pixelSize: 13
                                }
                            }
                            popup: Popup {
                                y: controlModeBox.height + 4
                                width: controlModeBox.width
                                implicitHeight: contentItem.implicitHeight + 8
                                padding: 4
                                background: Rectangle {
                                    color: "#101724"
                                    radius: 8
                                    border.color: root.borderSubtle
                                    border.width: 1
                                }
                                contentItem: ListView {
                                    clip: true
                                    implicitHeight: contentHeight
                                    model: controlModeBox.delegateModel
                                }
                            }
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 16
                        Text {
                            text: "Approval Timeout (seconds)"
                            color: root.textPrimary
                            font.pixelSize: 13
                            Layout.fillWidth: true
                        }
                        StyledSpinBox { id: approvalTimeoutSpin; from: 2; to: 120; stepSize: 5 }
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 4
                        Text { text: "Excluded Sensitive Windows (comma-separated)"; color: root.textPrimary; font.pixelSize: 13 }
                        StyledTextField {
                            id: excludedWindowsField
                            Layout.fillWidth: true
                            placeholderText: "keepassxc, 1password, bitwarden, private browsing"
                        }
                    }
                }

                // 4. Context & Logging
                SectionCard {
                    visible: root.activeTab === "context"
                    heading: "Context & System"
                    subtitle: "Configure rolling conversation memory window, model KV context length (num_ctx), and runtime logging."

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 12

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Max History Turns"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledSpinBox { id: maxHistorySpin; from: 2; to: 200; Layout.fillWidth: true }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Max Context Chars"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledSpinBox { id: maxContextSpin; from: 500; to: 200000; stepSize: 1000; Layout.fillWidth: true }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Model Context (num_ctx)"; color: root.textPrimary; font.pixelSize: 12 }
                            StyledSpinBox { id: chatNumCtxSpin; from: 2048; to: 131072; stepSize: 4096; Layout.fillWidth: true }
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text { text: "Log Level"; color: root.textPrimary; font.pixelSize: 12 }
                            ComboBox {
                                id: logLevelBox
                                Layout.fillWidth: true
                                model: ["DEBUG", "INFO", "WARNING", "ERROR"]
                                font.pixelSize: 13
                                contentItem: Text {
                                    leftPadding: 11
                                    text: logLevelBox.displayText
                                    font: logLevelBox.font
                                    color: root.textPrimary
                                    verticalAlignment: Text.AlignVCenter
                                }
                                indicator: Text {
                                    x: logLevelBox.width - width - 10
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: "▾"
                                    color: root.textSecondary
                                }
                                background: Rectangle {
                                    implicitHeight: 34
                                    radius: 8
                                    color: root.bgInput
                                    border.width: 1
                                    border.color: logLevelBox.activeFocus ? root.borderFocus : root.borderSubtle
                                }
                                delegate: ItemDelegate {
                                    required property string modelData
                                    required property int index
                                    width: logLevelBox.width
                                    highlighted: logLevelBox.highlightedIndex === index
                                    background: Rectangle {
                                        color: parent.highlighted ? root.bgHover : "#101724"
                                    }
                                    contentItem: Text {
                                        text: modelData
                                        color: root.textPrimary
                                        font.pixelSize: 13
                                    }
                                }
                                popup: Popup {
                                    y: logLevelBox.height + 4
                                    width: logLevelBox.width
                                    implicitHeight: contentItem.implicitHeight + 8
                                    padding: 4
                                    background: Rectangle {
                                        color: "#101724"
                                        radius: 8
                                        border.width: 1
                                        border.color: root.borderSubtle
                                    }
                                    contentItem: ListView {
                                        clip: true
                                        implicitHeight: contentHeight
                                        model: logLevelBox.delegateModel
                                    }
                                }
                            }
                        }
                    }
                }

                // 4b. Memory, Notes & Recent Transcript
                SectionCard {
                    visible: root.activeTab === "memory"
                    heading: "Memory, Notes & Recent Transcript"
                    subtitle: "Inspect or remove saved persistent memories, local notes, and recent spoken turns."

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8
                        Text {
                            Layout.fillWidth: true
                            color: root.textSecondary
                            font.pixelSize: 12
                            text: root.savedMemories.length + " memories  •  " + root.savedNotes.length + " notes  •  " + root.recentTranscript.length + " recent turns"
                        }
                        Button {
                            text: "Refresh"
                            onClicked: root.refreshMemoryAndNotes()
                            contentItem: Text { text: parent.text; color: root.accentIce; font.pixelSize: 11; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                            background: Rectangle { implicitHeight: 28; implicitWidth: 72; radius: 7; color: parent.hovered ? root.bgHover : root.bgInput; border.width: 1; border.color: root.borderSubtle }
                        }
                        Button {
                            visible: root.recentTranscript.length > 0
                            text: "Clear Transcript"
                            onClicked: {
                                if (typeof settingsBridge !== "undefined" && settingsBridge) {
                                    settingsBridge.clearTranscript()
                                    root.refreshMemoryAndNotes()
                                }
                            }
                            contentItem: Text { text: parent.text; color: root.dangerSoft; font.pixelSize: 11; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                            background: Rectangle { implicitHeight: 28; implicitWidth: 108; radius: 7; color: parent.hovered ? "#2a1b24" : root.bgInput; border.width: 1; border.color: "#4a2732" }
                        }
                    }

                    // Memory persistence & backup health banner
                    Rectangle {
                        visible: !!(root.memoryHealth && (root.memoryHealth.backup_stale || root.memoryHealth.load_failed || root.memoryHealth.recovered_from_backup || root.memoryHealth.corrupt_backup || root.memoryHealth.has_backup))
                        Layout.fillWidth: true
                        implicitHeight: healthCol.implicitHeight + 14
                        radius: 8
                        color: (root.memoryHealth.backup_stale || root.memoryHealth.load_failed)
                            ? "#2a1b24"
                            : ((root.memoryHealth.recovered_from_backup || root.memoryHealth.corrupt_backup) ? "#272216" : "#13222b")
                        border.width: 1
                        border.color: (root.memoryHealth.backup_stale || root.memoryHealth.load_failed)
                            ? "#5c2e3e"
                            : ((root.memoryHealth.recovered_from_backup || root.memoryHealth.corrupt_backup) ? "#5a4924" : "#224052")

                        ColumnLayout {
                            id: healthCol
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.verticalCenter: parent.verticalCenter
                            anchors.leftMargin: 10
                            anchors.rightMargin: 10
                            spacing: 2

                            Text {
                                Layout.fillWidth: true
                                wrapMode: Text.WordWrap
                                font.pixelSize: 11
                                font.weight: Font.Medium
                                color: (root.memoryHealth.backup_stale || root.memoryHealth.load_failed)
                                    ? root.dangerSoft
                                    : ((root.memoryHealth.recovered_from_backup || root.memoryHealth.corrupt_backup) ? "#f2cf7e" : root.accentGlow)
                                text: root.memoryHealth.load_failed
                                    ? ("Memory load failed (" + (root.memoryHealth.backup_error || "error") + ")")
                                    : (root.memoryHealth.backup_stale
                                        ? ("Backup stale — primary memory is intact, but backup mirror failed" + (root.memoryHealth.backup_error ? (": " + root.memoryHealth.backup_error) : ""))
                                        : ((root.memoryHealth.recovered_from_backup || root.memoryHealth.corrupt_backup)
                                            ? ("Backup recovery active" + (root.memoryHealth.corrupt_backup ? (" • damaged file archived as " + root.memoryHealth.corrupt_backup) : ""))
                                            : "Persistence healthy • atomic backup mirror synced"))
                            }
                        }
                    }

                    // Persistent memories
                    Text {
                        visible: root.savedMemories.length > 0
                        text: "Saved Memories"
                        color: root.textPrimary
                        font.pixelSize: 12
                        font.weight: Font.Medium
                    }
                    Repeater {
                        model: root.savedMemories
                        delegate: Rectangle {
                            required property var modelData
                            readonly property var histEvents: (modelData && modelData.history) ? modelData.history : []
                            Layout.fillWidth: true
                            implicitHeight: memCardCol.implicitHeight + 16
                            radius: 8
                            color: root.bgInput
                            border.width: 1
                            border.color: root.borderSubtle

                            ColumnLayout {
                                id: memCardCol
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                anchors.leftMargin: 10
                                anchors.rightMargin: 8
                                spacing: 6

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6

                                    Text {
                                        text: modelData.key || ""
                                        color: root.accentIce
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                    }
                                    Rectangle {
                                        radius: 5
                                        color: "#1a283c"
                                        border.width: 1
                                        border.color: root.borderSubtle
                                        implicitHeight: 18
                                        implicitWidth: catLbl.implicitWidth + 10
                                        Text {
                                            id: catLbl
                                            anchors.centerIn: parent
                                            text: modelData.category || "general"
                                            color: root.textSecondary
                                            font.pixelSize: 10
                                        }
                                    }
                                    Rectangle {
                                        visible: (modelData.provenance || "user") !== "user"
                                        radius: 5
                                        color: "#2b2416"
                                        border.width: 1
                                        border.color: "#5a4924"
                                        implicitHeight: 18
                                        implicitWidth: provLbl.implicitWidth + 10
                                        Text {
                                            id: provLbl
                                            anchors.centerIn: parent
                                            text: modelData.provenance || ""
                                            color: "#f2cf7e"
                                            font.pixelSize: 10
                                        }
                                    }
                                    Item { Layout.fillWidth: true }
                                    Button {
                                        text: "×"
                                        onClicked: {
                                            settingsBridge.deleteMemory(modelData.key || modelData.id || "")
                                            root.refreshMemoryAndNotes()
                                        }
                                        contentItem: Text { text: "×"; color: root.dangerSoft; font.pixelSize: 15; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                                        background: Rectangle { implicitWidth: 24; implicitHeight: 24; radius: 6; color: parent.hovered ? "#2a1b24" : "transparent" }
                                    }
                                }

                                Text {
                                    Layout.fillWidth: true
                                    text: modelData.value || ""
                                    color: root.textPrimary
                                    font.pixelSize: 12
                                    wrapMode: Text.WordWrap
                                }

                                // Structured chronological history timeline
                                ColumnLayout {
                                    visible: histEvents.length > 0
                                    Layout.fillWidth: true
                                    Layout.leftMargin: 6
                                    spacing: 4

                                    Text {
                                        text: "Chronological History (" + histEvents.length + " events)"
                                        color: root.textSecondary
                                        font.pixelSize: 10
                                        font.weight: Font.Medium
                                    }

                                    Repeater {
                                        model: histEvents
                                        delegate: Rectangle {
                                            required property var modelData
                                            Layout.fillWidth: true
                                            implicitHeight: evCol.implicitHeight + 8
                                            radius: 6
                                            color: "#0f1726"
                                            border.width: 1
                                            border.color: "#1e2c42"

                                            ColumnLayout {
                                                id: evCol
                                                anchors.left: parent.left
                                                anchors.right: parent.right
                                                anchors.verticalCenter: parent.verticalCenter
                                                anchors.leftMargin: 8
                                                anchors.rightMargin: 8
                                                spacing: 2

                                                RowLayout {
                                                    Layout.fillWidth: true
                                                    spacing: 6
                                                    Text {
                                                        text: "#" + String(modelData.seq || "")
                                                        color: root.accentIce
                                                        font.pixelSize: 10
                                                        font.weight: Font.DemiBold
                                                    }
                                                    Text {
                                                        Layout.fillWidth: true
                                                        text: modelData.value || ""
                                                        color: root.textPrimary
                                                        font.pixelSize: 11
                                                        wrapMode: Text.WordWrap
                                                    }
                                                    Rectangle {
                                                        radius: 4
                                                        color: "#1b283b"
                                                        implicitHeight: 16
                                                        implicitWidth: kindLbl.implicitWidth + 8
                                                        Text {
                                                            id: kindLbl
                                                            anchors.centerIn: parent
                                                            text: modelData.kind || "transition"
                                                            color: root.accentGlow
                                                            font.pixelSize: 9
                                                        }
                                                    }
                                                }

                                                Text {
                                                    Layout.fillWidth: true
                                                    color: root.textSecondary
                                                    font.pixelSize: 10
                                                    wrapMode: Text.WordWrap
                                                    text: {
                                                        const parts = []
                                                        if (modelData.occurred_at)
                                                            parts.push("occurred: " + modelData.occurred_at)
                                                        const rec = root.formatEpochMs(modelData.recorded_ms)
                                                        if (rec)
                                                            parts.push("recorded: " + rec)
                                                        return parts.join("  •  ")
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Local notes
                    Text {
                        visible: root.savedNotes.length > 0
                        text: "Saved Notes"
                        color: root.textPrimary
                        font.pixelSize: 12
                        font.weight: Font.Medium
                    }
                    Repeater {
                        model: root.savedNotes
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: noteRow.implicitHeight + 12
                            radius: 8
                            color: root.bgInput
                            border.width: 1
                            border.color: root.borderSubtle

                            RowLayout {
                                id: noteRow
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                anchors.leftMargin: 10
                                anchors.rightMargin: 6
                                spacing: 8
                                ColumnLayout {
                                    Layout.fillWidth: true
                                    spacing: 2
                                    Text { text: modelData.title || ""; color: root.accentIce; font.pixelSize: 12; font.weight: Font.Medium }
                                    Text { text: modelData.content || ""; color: root.textSecondary; font.pixelSize: 11; wrapMode: Text.WordWrap; Layout.fillWidth: true }
                                }
                                Button {
                                    text: "×"
                                    onClicked: {
                                        settingsBridge.deleteNote(modelData.title || "")
                                        root.refreshMemoryAndNotes()
                                    }
                                    contentItem: Text { text: "×"; color: root.dangerSoft; font.pixelSize: 15; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
                                    background: Rectangle { implicitWidth: 24; implicitHeight: 24; radius: 6; color: parent.hovered ? "#2a1b24" : "transparent" }
                                }
                            }
                        }
                    }

                    // Recent transcript turns
                    Text {
                        visible: root.recentTranscript.length > 0
                        text: "Recent Conversation"
                        color: root.textPrimary
                        font.pixelSize: 12
                        font.weight: Font.Medium
                    }
                    Repeater {
                        model: root.recentTranscript
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: txCol.implicitHeight + 10
                            radius: 8
                            color: modelData.role === "user" ? "#111b2a" : "#0e1522"
                            border.width: 1
                            border.color: root.borderSubtle

                            ColumnLayout {
                                id: txCol
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.top: parent.top
                                anchors.margins: 6
                                spacing: 2
                                Text {
                                    text: (modelData.role === "user" ? "You" : "Autum") + (modelData.timestamp ? ("  •  " + modelData.timestamp) : "")
                                    color: modelData.role === "user" ? root.accentGlow : root.accentIce
                                    font.pixelSize: 10
                                    font.weight: Font.DemiBold
                                }
                                Text {
                                    text: modelData.text || ""
                                    color: root.textPrimary
                                    font.pixelSize: 12
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }
                            }
                        }
                    }
                }

                // 5. Self-Diagnosis & Problem Log
                SectionCard {
                    id: diagCard
                    visible: root.activeTab === "diagnostics"
                    heading: "Self-Diagnosis & Problem Log"
                    subtitle: "Live health checks across Ollama/VRAM, PipeWire microphone, desktop Eyes & Hands, permissions, and problems logged by Autum (~/.local/share/autum/diagnostics.jsonl)."

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 8

                        Text {
                            Layout.fillWidth: true
                            font.pixelSize: 12
                            font.weight: Font.Medium
                            color: root.diagnosticOverall === "error"
                                   ? root.dangerSoft
                                   : (root.diagnosticOverall === "warning" ? "#ebd39b" : root.accentGlow)
                            text: {
                                if (root.diagnosticChecks.length === 0)
                                    return "Click Run Self-Diagnosis to inspect all systems."
                                const label = root.diagnosticOverall === "error"
                                    ? "Action Required"
                                    : (root.diagnosticOverall === "warning" ? "Healthy with Warnings" : "All Systems Healthy")
                                return "Status: " + label + "  •  Logged problems: " + root.diagnosticProblems.length
                            }
                        }

                        Button {
                            text: "Run Self-Diagnosis"
                            onClicked: root.runSelfDiagnosis()
                            contentItem: Text {
                                text: parent.text
                                color: root.accentIce
                                font.pixelSize: 12
                                font.weight: Font.Medium
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                            background: Rectangle {
                                implicitHeight: 30
                                implicitWidth: 138
                                radius: 8
                                color: parent.hovered ? root.bgHover : root.bgInput
                                border.width: 1
                                border.color: root.borderSubtle
                            }
                        }

                        Button {
                            visible: root.diagnosticProblems.length > 0
                            text: "Clear Log"
                            onClicked: root.clearProblemLog()
                            contentItem: Text {
                                text: parent.text
                                color: root.dangerSoft
                                font.pixelSize: 12
                                horizontalAlignment: Text.AlignHCenter
                                verticalAlignment: Text.AlignVCenter
                            }
                            background: Rectangle {
                                implicitHeight: 30
                                implicitWidth: 84
                                radius: 8
                                color: parent.hovered ? "#2a1b24" : root.bgInput
                                border.width: 1
                                border.color: root.borderSubtle
                            }
                        }
                    }

                    // Subsystem health check cards
                    Repeater {
                        model: root.diagnosticChecks
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: checkCol.implicitHeight + 18
                            radius: 8
                            color: root.bgInput
                            border.width: 1
                            border.color: modelData.status === "error"
                                          ? "#6b2d39"
                                          : (modelData.status === "warning" ? "#5c4d26" : root.borderSubtle)

                            ColumnLayout {
                                id: checkCol
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.top: parent.top
                                anchors.margins: 9
                                spacing: 3

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 8
                                    Rectangle {
                                        radius: 6
                                        implicitWidth: 46
                                        implicitHeight: 18
                                        color: modelData.status === "error"
                                               ? "#3d1a22"
                                               : (modelData.status === "warning" ? "#382f16" : "#13332b")
                                        Text {
                                            anchors.centerIn: parent
                                            text: (modelData.status || "ok").toUpperCase()
                                            font.pixelSize: 10
                                            font.weight: Font.DemiBold
                                            color: modelData.status === "error"
                                                   ? root.dangerSoft
                                                   : (modelData.status === "warning" ? "#ebd39b" : root.accentGlow)
                                        }
                                    }
                                    Text {
                                        text: modelData.title || ""
                                        color: root.textPrimary
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        text: modelData.summary || ""
                                        color: root.textSecondary
                                        font.pixelSize: 12
                                        elide: Text.ElideRight
                                    }
                                }

                                Text {
                                    visible: Boolean(modelData.details)
                                    text: modelData.details || ""
                                    color: root.textSecondary
                                    font.pixelSize: 11
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Text {
                                    visible: Boolean(modelData.suggestion)
                                    text: "Fix: " + (modelData.suggestion || "")
                                    color: root.accentIce
                                    font.pixelSize: 11
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }
                            }
                        }
                    }

                    // Logged problems list
                    Text {
                        text: root.diagnosticProblems.length > 0
                              ? "Recent Logged Problems (from runtime & Autum agent):"
                              : "No runtime or agent problems logged in diagnostics.jsonl."
                        color: root.textPrimary
                        font.pixelSize: 12
                        font.weight: Font.Medium
                    }

                    Repeater {
                        model: root.diagnosticProblems
                        delegate: Rectangle {
                            required property var modelData
                            Layout.fillWidth: true
                            implicitHeight: probCol.implicitHeight + 16
                            radius: 8
                            color: "#0e1522"
                            border.width: 1
                            border.color: modelData.severity === "error" ? "#6b2d39" : "#2b3b54"

                            ColumnLayout {
                                id: probCol
                                anchors.left: parent.left
                                anchors.right: parent.right
                                anchors.top: parent.top
                                anchors.margins: 8
                                spacing: 2

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6
                                    Text {
                                        text: "[" + (modelData.severity || "warning").toUpperCase() + "] " + (modelData.component || "general")
                                        color: modelData.severity === "error" ? root.dangerSoft : "#ebd39b"
                                        font.pixelSize: 11
                                        font.weight: Font.DemiBold
                                    }
                                    Text {
                                        Layout.fillWidth: true
                                        horizontalAlignment: Text.AlignRight
                                        text: (modelData.timestamp || "") + (modelData.source ? (" • " + modelData.source) : "")
                                        color: root.textSecondary
                                        font.pixelSize: 10
                                    }
                                }

                                Text {
                                    text: modelData.summary || ""
                                    color: root.textPrimary
                                    font.pixelSize: 12
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Text {
                                    visible: Boolean(modelData.details)
                                    text: modelData.details || ""
                                    color: root.textSecondary
                                    font.pixelSize: 11
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }

                                Text {
                                    visible: Boolean(modelData.suggestion)
                                    text: "Suggested fix: " + (modelData.suggestion || "")
                                    color: root.accentIce
                                    font.pixelSize: 11
                                    wrapMode: Text.WordWrap
                                    Layout.fillWidth: true
                                }
                            }
                        }
                    }
                }
            }
        }
        }

        // Sticky Footer
        Rectangle {
            Layout.fillWidth: true
            implicitHeight: 62
            color: "#0f1521"
            Rectangle {
                anchors.top: parent.top
                anchors.left: parent.left
                anchors.right: parent.right
                height: 1
                color: root.borderSubtle
            }

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 20
                anchors.rightMargin: 20
                spacing: 10

                Button {
                    text: "Reset Defaults"
                    onClicked: {
                        if (typeof settingsBridge !== "undefined" && settingsBridge) {
                            root.applyDict(settingsBridge.defaultSettings())
                            root.statusError = false
                            root.statusText = "Defaults loaded (click Save & Apply)"
                        }
                    }
                    contentItem: Text {
                        text: parent.text
                        color: root.textSecondary
                        font.pixelSize: 12
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    background: Rectangle {
                        implicitHeight: 34
                        implicitWidth: 112
                        radius: 8
                        color: parent.hovered ? root.bgHover : "transparent"
                        border.width: 1
                        border.color: root.borderSubtle
                    }
                }

                Text {
                    Layout.fillWidth: true
                    text: root.statusText
                    color: root.statusError ? root.dangerSoft : root.accentGlow
                    font.pixelSize: 12
                    elide: Text.ElideRight
                    horizontalAlignment: Text.AlignHCenter
                }

                Button {
                    text: "Close"
                    onClicked: root.visible = false
                    contentItem: Text {
                        text: parent.text
                        color: root.textPrimary
                        font.pixelSize: 13
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    background: Rectangle {
                        implicitHeight: 36
                        implicitWidth: 84
                        radius: 8
                        color: parent.hovered ? root.bgHover : root.bgInput
                        border.width: 1
                        border.color: root.borderSubtle
                    }
                }

                Button {
                    text: "Save & Apply"
                    onClicked: root.saveSettings()
                    contentItem: Text {
                        text: parent.text
                        color: "#0b0f17"
                        font.pixelSize: 13
                        font.weight: Font.DemiBold
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                    background: Rectangle {
                        implicitHeight: 36
                        implicitWidth: 124
                        radius: 8
                        color: parent.pressed ? "#5faec9" : (parent.hovered ? "#9ad8f2" : root.accentIce)
                    }
                }
            }
        }
    }
}
