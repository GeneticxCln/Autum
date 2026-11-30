// Modular "Personality & Style" Settings tab — Persona Gallery, Live 3D Bubble
// Preview, Custom Persona & Bubble Designer, Voice Pairing, and Style Dials.
import QtQuick
import QtQuick.Window
import QtQuick.Layouts
import QtQuick.Controls.Basic
import Autum 1.0

ColumnLayout {
    id: tab
    Layout.fillWidth: true
    spacing: 16

    // Palette & state bindings supplied by SettingsWindow
    property color bgCard: "#121926"
    property color bgInput: "#0d131e"
    property color bgHover: "#1b2638"
    property color borderSubtle: "#223047"
    property color borderFocus: "#7cc7e8"
    property color textPrimary: "#e6eef8"
    property color textSecondary: "#8ea3be"
    property color accentIce: "#7cc7e8"
    property color accentGlow: "#b4f0dc"
    property color dangerSoft: "#e89aa6"

    property var personas: []
    property var orbStyles: []
    property var speechSpeakers: ["serena", "vivian", "sohee", "ono_anna", "ryan", "aiden", "dylan", "eric", "uncle_fu"]
    property string selectedPersonaId: "autum"
    property bool personaAutoVoice: true
    property string styleVerbosity: "balanced"
    property string styleWarmth: "balanced"
    property string styleHumor: "dry_wit"
    property string styleDirectness: "balanced"
    property string styleCustomInstructions: ""
    property bool voiceTesting: false
    property string voiceTestText: ""
    property bool voiceTestOk: true

    // Signals back to SettingsWindow (single owner of root.* config state — never break QML bindings!)
    signal personaSelected(var personaObj)
    signal previewVoiceRequested(var personaObj)
    signal personasMutated(string selectId, string statusMsg)
    signal styleValueUpdated(string field, var value)
    signal resetDialsRequested(var personaObj)

    // Inline custom persona editor state
    property bool editorOpen: false
    property bool editorIsNew: true
    property string edId: ""
    property string edName: ""
    property string edArchetype: "Custom"
    property string edTagline: ""
    property string edPrompt: ""
    property string edAliases: ""
    property string edSample: ""
    property string edSpeechVoice: "serena"
    property string edSpeechInst: "Warm, grounded, clear conversational tone"
    property string edOllamaVoice: "female-american-english"
    property string edOrbStyle: "stardust_face"
    property string edPrimaryColor: "#dce6f2"
    property string edAccentColor: "#7cc7e8"
    property string edCoreColor: "#0c1320"
    property string edSpeakingColor: "#d8ecff"
    property real edMotionScale: 1.0
    property real edRimGlow: 1.0
    property bool edShowFace: true
    property string edDefaultVerbosity: "balanced"
    property string edDefaultWarmth: "balanced"
    property string edDefaultHumor: "dry_wit"
    property string edDefaultDirectness: "balanced"
    property string editorError: ""

    property bool showPromptPreview: false
    property string promptPreviewText: ""

    // Quick preset color palettes for the bubble designer
    readonly property var colorPresets: [
        { "name": "Silver Ice", "primary": "#dce6f2", "accent": "#7cc7e8", "core": "#0c1320", "speaking": "#d8ecff" },
        { "name": "Solar Prism", "primary": "#ffd6b8", "accent": "#ff7a90", "core": "#1e0f1c", "speaking": "#ffe4a8" },
        { "name": "Ultraviolet", "primary": "#e2dcff", "accent": "#9b7cff", "core": "#0e0b1a", "speaking": "#c9b8ff" },
        { "name": "Emerald Mist", "primary": "#d4f5e9", "accent": "#4fd1a5", "core": "#091815", "speaking": "#b8f7df" },
        { "name": "Crimson Gold", "primary": "#ffe6b3", "accent": "#e85d75", "core": "#1a0d12", "speaking": "#ffd17a" },
        { "name": "Arctic Rose", "primary": "#f5dce8", "accent": "#e07ab8", "core": "#180d17", "speaking": "#ffd4ec" }
    ]

    readonly property var selectedPersona: {
        for (let i = 0; i < personas.length; i++) {
            if (personas[i] && personas[i].id === selectedPersonaId)
                return personas[i]
        }
        return personas.length > 0 ? personas[0] : null
    }

    readonly property var previewBubble: editorOpen
        ? ({
            "orb_style": edOrbStyle,
            "primary_color": edPrimaryColor,
            "accent_color": edAccentColor,
            "core_color": edCoreColor,
            "speaking_color": edSpeakingColor,
            "motion_scale": edMotionScale,
            "rim_glow": edRimGlow,
            "show_face": edOrbStyle === "pure_nebula" ? false : edShowFace
        })
        : (selectedPersona && selectedPersona.bubble
            ? selectedPersona.bubble
            : ({
                "orb_style": "stardust_face",
                "primary_color": "#dce6f2",
                "accent_color": "#7cc7e8",
                "core_color": "#0c1320",
                "speaking_color": "#d8ecff",
                "motion_scale": 1.0,
                "rim_glow": 1.0,
                "show_face": true
            }))

    function refreshPromptPreview() {
        if (typeof settingsBridge === "undefined" || !settingsBridge || typeof settingsBridge.previewPersonaPrompt !== "function")
            return
        promptPreviewText = settingsBridge.previewPersonaPrompt({
            "persona": selectedPersonaId,
            "style_verbosity": styleVerbosity,
            "style_warmth": styleWarmth,
            "style_humor": styleHumor,
            "style_directness": styleDirectness,
            "style_custom_instructions": styleCustomInstructions
        })
    }

    function syncEditorInputs() {
        edNameField.text = edName
        edArchetypeField.text = edArchetype
        edTaglineField.text = edTagline
        edPromptArea.text = edPrompt
        edAliasesField.text = edAliases
        edSampleField.text = edSample
        const voiceVal = edSpeechVoice
        const spIdx = tab.speechSpeakers.indexOf(voiceVal)
        edSpeechVoiceBox.currentIndex = spIdx
        edSpeechVoiceBox.editText = voiceVal
        edSpeechVoice = voiceVal
        edSpeechInstField.text = edSpeechInst
        edPrimaryField.text = edPrimaryColor
        edAccentField.text = edAccentColor
        edCoreField.text = edCoreColor
        edSpeakingField.text = edSpeakingColor
    }

    function openNewEditor(templatePersona) {
        editorError = ""
        editorIsNew = true
        edId = ""
        if (templatePersona) {
            edName = templatePersona.name + " Copy"
            edArchetype = templatePersona.archetype || "Custom"
            edTagline = templatePersona.tagline || ""
            edPrompt = templatePersona.personality_prompt || ""
            edAliases = ""
            edSample = templatePersona.sample_line || ""
            edSpeechVoice = templatePersona.speech_voice || "serena"
            edSpeechInst = templatePersona.speech_instructions || "Warm, natural, clear"
            edOllamaVoice = templatePersona.ollama_voice || "female-american-english"
            const b = templatePersona.bubble || {}
            edOrbStyle = b.orb_style || "stardust_face"
            edPrimaryColor = b.primary_color || "#dce6f2"
            edAccentColor = b.accent_color || "#7cc7e8"
            edCoreColor = b.core_color || "#0c1320"
            edSpeakingColor = b.speaking_color || "#d8ecff"
            edMotionScale = Number(b.motion_scale || 1.0)
            edRimGlow = Number(b.rim_glow || 1.0)
            edShowFace = b.show_face !== false
            edDefaultVerbosity = templatePersona.default_verbosity || styleVerbosity
            edDefaultWarmth = templatePersona.default_warmth || styleWarmth
            edDefaultHumor = templatePersona.default_humor || styleHumor
            edDefaultDirectness = templatePersona.default_directness || styleDirectness
        } else {
            edName = ""
            edArchetype = "Custom"
            edTagline = ""
            edPrompt = "You are Aria, a warm, clever, attentive local voice companion on Linux."
            edAliases = ""
            edSample = "Hey, ready whenever you want to get started."
            edSpeechVoice = "serena"
            edSpeechInst = "Warm, clear, natural conversational cadence"
            edOllamaVoice = "female-american-english"
            edOrbStyle = "stardust_face"
            edPrimaryColor = "#f5dce8"
            edAccentColor = "#e07ab8"
            edCoreColor = "#180d17"
            edSpeakingColor = "#ffd4ec"
            edMotionScale = 1.0
            edRimGlow = 1.05
            edShowFace = true
            edDefaultVerbosity = styleVerbosity
            edDefaultWarmth = styleWarmth
            edDefaultHumor = styleHumor
            edDefaultDirectness = styleDirectness
        }
        syncEditorInputs()
        editorOpen = true
    }

    function openEditEditor(p) {
        if (!p || p.builtin)
            return
        editorError = ""
        editorIsNew = false
        edId = p.id || ""
        edName = p.name || ""
        edArchetype = p.archetype || "Custom"
        edTagline = p.tagline || ""
        edPrompt = p.personality_prompt || ""
        edAliases = (p.wake_aliases || []).join(", ")
        edSample = p.sample_line || ""
        edSpeechVoice = p.speech_voice || "serena"
        edSpeechInst = p.speech_instructions || "Warm, clear, natural"
        edOllamaVoice = p.ollama_voice || "female-american-english"
        const b = p.bubble || {}
        edOrbStyle = b.orb_style || "stardust_face"
        edPrimaryColor = b.primary_color || "#dce6f2"
        edAccentColor = b.accent_color || "#7cc7e8"
        edCoreColor = b.core_color || "#0c1320"
        edSpeakingColor = b.speaking_color || "#d8ecff"
        edMotionScale = Number(b.motion_scale || 1.0)
        edRimGlow = Number(b.rim_glow || 1.0)
        edShowFace = b.show_face !== false
        edDefaultVerbosity = p.default_verbosity || "balanced"
        edDefaultWarmth = p.default_warmth || "balanced"
        edDefaultHumor = p.default_humor || "dry_wit"
        edDefaultDirectness = p.default_directness || "balanced"
        syncEditorInputs()
        editorOpen = true
    }

    function saveEditorPersona() {
        if (typeof settingsBridge === "undefined" || !settingsBridge || typeof settingsBridge.saveCustomPersona !== "function")
            return
        if (!edName.trim()) {
            editorError = "Please enter a persona name."
            return
        }
        if (!edPrompt.trim()) {
            editorError = "Please enter a personality prompt."
            return
        }
        const aliases = edAliases.split(",").map(s => s.trim()).filter(s => s.length > 0)
        const payload = {
            "id": editorIsNew ? "" : edId,
            "name": edName.trim(),
            "archetype": edArchetype.trim() || "Custom",
            "tagline": edTagline.trim(),
            "personality_prompt": edPrompt.trim(),
            "wake_aliases": aliases,
            "sample_line": edSample.trim(),
            "speech_voice": edSpeechVoice.trim() || "serena",
            "speech_instructions": edSpeechInst.trim(),
            "ollama_voice": edOllamaVoice.trim() || "female-american-english",
            "default_verbosity": edDefaultVerbosity,
            "default_warmth": edDefaultWarmth,
            "default_humor": edDefaultHumor,
            "default_directness": edDefaultDirectness,
            "bubble": {
                "orb_style": edOrbStyle,
                "primary_color": edPrimaryColor.trim(),
                "accent_color": edAccentColor.trim(),
                "core_color": edCoreColor.trim(),
                "speaking_color": edSpeakingColor.trim(),
                "motion_scale": edMotionScale,
                "rim_glow": edRimGlow,
                "show_face": edOrbStyle === "pure_nebula" ? false : edShowFace
            }
        }
        const res = settingsBridge.saveCustomPersona(payload)
        if (res && res.ok && res.persona) {
            editorOpen = false
            editorError = ""
            tab.personasMutated(res.persona.id, "Saved custom persona \"" + res.persona.name + "\"")
        } else {
            editorError = (res && res.error) ? res.error : "Failed to save custom persona."
        }
    }

    function deletePersona(pid, pname) {
        if (typeof settingsBridge === "undefined" || !settingsBridge || typeof settingsBridge.deleteCustomPersona !== "function")
            return
        const res = settingsBridge.deleteCustomPersona(pid)
        if (res && res.ok) {
            if (editorOpen && !editorIsNew && edId === pid) {
                editorOpen = false
                edId = ""
                editorError = ""
            }
            const nextId = res.reset_to ? res.reset_to : (selectedPersonaId === pid ? "autum" : selectedPersonaId)
            tab.personasMutated(nextId, "Deleted custom persona \"" + pname + "\"")
        } else {
            editorError = (res && res.error) ? res.error : "Could not delete persona."
        }
    }

    onSelectedPersonaIdChanged: refreshPromptPreview()
    onStyleVerbosityChanged: refreshPromptPreview()
    onStyleWarmthChanged: refreshPromptPreview()
    onStyleHumorChanged: refreshPromptPreview()
    onStyleDirectnessChanged: refreshPromptPreview()
    onStyleCustomInstructionsChanged: refreshPromptPreview()
    onVisibleChanged: {
        if (visible)
            refreshPromptPreview()
    }

    // Reusable styled local controls
    component CardBox: Rectangle {
        default property alias body: innerCol.data
        property string title: ""
        property string subtitle: ""
        Layout.fillWidth: true
        implicitHeight: innerCol.implicitHeight + 32
        radius: 12
        color: tab.bgCard
        border.width: 1
        border.color: tab.borderSubtle

        ColumnLayout {
            id: innerCol
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.margins: 16
            spacing: 12

            ColumnLayout {
                visible: title !== ""
                spacing: 2
                Layout.fillWidth: true
                Text {
                    text: title
                    color: tab.textPrimary
                    font.pixelSize: 15
                    font.weight: Font.DemiBold
                }
                Text {
                    visible: subtitle !== ""
                    text: subtitle
                    color: tab.textSecondary
                    font.pixelSize: 12
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
            }
        }
    }

    component PillSegment: RowLayout {
        property string label: ""
        property var options: []
        property string currentValue: ""
        signal picked(string val)
        Layout.fillWidth: true
        spacing: 8

        Text {
            text: label
            color: tab.textPrimary
            font.pixelSize: 13
            Layout.preferredWidth: 130
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Repeater {
                model: options
                delegate: Button {
                    required property var modelData
                    readonly property bool active: currentValue === modelData.value
                    Layout.fillWidth: true
                    implicitHeight: 32
                    text: modelData.label
                    onClicked: picked(modelData.value)
                    background: Rectangle {
                        radius: 8
                        color: active ? "#173245" : (parent.hovered ? tab.bgHover : tab.bgInput)
                        border.width: 1
                        border.color: active ? tab.accentIce : tab.borderSubtle
                    }
                    contentItem: Text {
                        text: parent.text
                        color: active ? tab.accentGlow : tab.textSecondary
                        font.pixelSize: 12
                        font.weight: active ? Font.DemiBold : Font.Normal
                        horizontalAlignment: Text.AlignHCenter
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
        }
    }

    component InputBox: TextField {
        Layout.fillWidth: true
        implicitHeight: 34
        color: tab.textPrimary
        placeholderTextColor: "#5c708a"
        font.pixelSize: 12
        leftPadding: 10
        rightPadding: 10
        selectionColor: "#2c5f78"
        background: Rectangle {
            radius: 8
            color: tab.bgInput
            border.width: 1
            border.color: parent.activeFocus ? tab.borderFocus : tab.borderSubtle
        }
    }

    // 1. Live 3D Persona & Bubble Showcase Card
    CardBox {
        title: tab.editorOpen
               ? ("Live Bubble Preview — " + (tab.edName.trim() || "Custom Persona"))
               : (tab.selectedPersona ? (tab.selectedPersona.name + " — " + tab.selectedPersona.archetype) : "Active Persona")
        subtitle: tab.editorOpen
                  ? "Adjust orb style, colors, glow, and motion below to preview her live 3D presence."
                  : (tab.selectedPersona ? tab.selectedPersona.tagline : "Pick a persona with her own personality, voice, and 3D orb design.")

        RowLayout {
            Layout.fillWidth: true
            spacing: 18

            // Live animated 3D FaceCloud orb preview
            Rectangle {
                implicitWidth: 138
                implicitHeight: 138
                radius: 14
                color: "#080c13"
                border.width: 1
                border.color: tab.borderSubtle
                clip: true

                property real previewPhase: 0
                property real previewSpin: 0
                property real previewLastTick: Date.now()

                Timer {
                    interval: 40
                    running: tab.visible && tab.Window.window !== null && tab.Window.window.visible && tab.Window.window.visibility !== Window.Minimized
                    repeat: true
                    onTriggered: {
                        const now = Date.now()
                        const dt = Math.min((now - parent.previewLastTick) / 1000, 0.1)
                        parent.previewLastTick = now
                        const mScale = Number(tab.previewBubble.motion_scale || 1.0)
                        parent.previewPhase += dt
                        parent.previewSpin += 0.24 * mScale * dt
                        previewCloud.redraw()
                    }
                }

                FaceCloud {
                    id: previewCloud
                    anchors.fill: parent
                    orbRadius: 48
                    tint: tab.previewBubble.primary_color || "#dce6f2"
                    accentTint: tab.previewBubble.accent_color || "#7cc7e8"
                    coreTint: tab.previewBubble.core_color || "#0c1320"
                    orbStyle: tab.previewBubble.orb_style || "stardust_face"
                    rimGlow: Number(tab.previewBubble.rim_glow || 1.0)
                    showFace: tab.previewBubble.show_face !== false
                    voice: tab.voiceTesting ? 0.45 : 0.0
                    speaking: tab.voiceTesting
                    spin: parent.previewSpin
                    phase: parent.previewPhase
                    gather: 1.0
                    loose: 0.10
                    brightness: 0.96
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 8

                Flow {
                    Layout.fillWidth: true
                    spacing: 6

                    Rectangle {
                        radius: 9
                        implicitHeight: 22
                        implicitWidth: stylePillLbl.implicitWidth + 16
                        color: "#152336"
                        border.width: 1
                        border.color: tab.previewBubble.accent_color || tab.accentIce
                        Text {
                            id: stylePillLbl
                            anchors.centerIn: parent
                            text: "Orb: " + (tab.previewBubble.orb_style_label || tab.previewBubble.orb_style || "stardust_face")
                            color: tab.textPrimary
                            font.pixelSize: 11
                            font.weight: Font.Medium
                        }
                    }

                    Rectangle {
                        radius: 9
                        implicitHeight: 22
                        implicitWidth: voicePillLbl.implicitWidth + 16
                        color: "#132931"
                        border.width: 1
                        border.color: "#2c6b78"
                        Text {
                            id: voicePillLbl
                            anchors.centerIn: parent
                            text: "Voice: " + (tab.editorOpen ? tab.edSpeechVoice : (tab.selectedPersona ? tab.selectedPersona.speech_voice : "serena"))
                            color: tab.accentGlow
                            font.pixelSize: 11
                            font.weight: Font.Medium
                        }
                    }

                    Rectangle {
                        visible: !tab.editorOpen && tab.selectedPersona && tab.selectedPersona.wake_aliases && tab.selectedPersona.wake_aliases.length > 0
                        radius: 9
                        implicitHeight: 22
                        implicitWidth: wakePillLbl.implicitWidth + 16
                        color: "#1a2233"
                        border.width: 1
                        border.color: tab.borderSubtle
                        Text {
                            id: wakePillLbl
                            anchors.centerIn: parent
                            text: "Wake: \"" + (tab.selectedPersona ? tab.selectedPersona.name : "Autum") + "\""
                            color: tab.textSecondary
                            font.pixelSize: 11
                        }
                    }
                }

                Text {
                    visible: !tab.editorOpen && tab.selectedPersona
                    text: tab.selectedPersona ? ("\"" + tab.selectedPersona.sample_line + "\"") : ""
                    color: tab.textSecondary
                    font.pixelSize: 12
                    font.italic: true
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }

                RowLayout {
                    spacing: 8
                    Layout.topMargin: 2

                    Button {
                        text: tab.voiceTesting ? "Playing Preview..." : "Preview Voice"
                        enabled: !tab.voiceTesting && tab.selectedPersona !== null
                        implicitHeight: 32
                        leftPadding: 14
                        rightPadding: 14
                        onClicked: {
                            if (tab.editorOpen) {
                                tab.previewVoiceRequested({
                                    "name": tab.edName.trim() || "Preview",
                                    "speech_voice": tab.edSpeechVoice,
                                    "speech_instructions": tab.edSpeechInst,
                                    "ollama_voice": tab.edOllamaVoice,
                                    "sample_line": tab.edSample.trim() || "Hey, this is my custom voice preview."
                                })
                            } else if (tab.selectedPersona) {
                                tab.previewVoiceRequested(tab.selectedPersona)
                            }
                        }
                        background: Rectangle {
                            radius: 8
                            color: parent.hovered ? "#1e3a4c" : "#152a38"
                            border.width: 1
                            border.color: tab.accentIce
                        }
                        contentItem: Text {
                            text: parent.text
                            color: tab.accentGlow
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }

                    Button {
                        visible: !tab.editorOpen && tab.selectedPersona !== null
                        text: "Duplicate & Customize"
                        implicitHeight: 32
                        leftPadding: 12
                        rightPadding: 12
                        onClicked: tab.openNewEditor(tab.selectedPersona)
                        background: Rectangle {
                            radius: 8
                            color: parent.hovered ? tab.bgHover : tab.bgInput
                            border.width: 1
                            border.color: tab.borderSubtle
                        }
                        contentItem: Text {
                            text: parent.text
                            color: tab.textPrimary
                            font.pixelSize: 12
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }

                    Button {
                        visible: !tab.editorOpen
                        text: "+ New Persona"
                        implicitHeight: 32
                        leftPadding: 12
                        rightPadding: 12
                        onClicked: tab.openNewEditor(null)
                        background: Rectangle {
                            radius: 8
                            color: parent.hovered ? tab.bgHover : tab.bgInput
                            border.width: 1
                            border.color: tab.borderSubtle
                        }
                        contentItem: Text {
                            text: parent.text
                            color: tab.accentIce
                            font.pixelSize: 12
                            font.weight: Font.Medium
                            horizontalAlignment: Text.AlignHCenter
                            verticalAlignment: Text.AlignVCenter
                        }
                    }
                }

                Text {
                    visible: tab.voiceTestText !== ""
                    text: tab.voiceTestText
                    color: tab.voiceTestOk ? tab.accentGlow : tab.dangerSoft
                    font.pixelSize: 11
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
            }
        }
    }

    // 2. Inline Custom Persona & Bubble Designer (shown on Create / Duplicate / Edit)
    CardBox {
        visible: tab.editorOpen
        title: tab.editorIsNew ? "Create Custom Persona & Bubble Design" : ("Edit Custom Persona — " + tab.edName)
        subtitle: "Define her personality, voice pairing, and custom 3D orb design. Core memory & safety rules always remain protected."

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 12
            rowSpacing: 8

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text { text: "Name"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox {
                    id: edNameField
                    placeholderText: "e.g. Aria"
                    onTextEdited: tab.edName = text
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text { text: "Archetype"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox {
                    id: edArchetypeField
                    placeholderText: "e.g. Warm Strategist"
                    onTextEdited: tab.edArchetype = text
                }
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            Text { text: "Short Tagline"; color: tab.textSecondary; font.pixelSize: 11 }
            InputBox {
                id: edTaglineField
                placeholderText: "One-line summary shown on her persona card"
                onTextEdited: tab.edTagline = text
            }
        }

        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            Text { text: "Personality Prompt"; color: tab.textSecondary; font.pixelSize: 11 }
            Rectangle {
                Layout.fillWidth: true
                implicitHeight: 84
                radius: 8
                color: tab.bgInput
                border.width: 1
                border.color: edPromptArea.activeFocus ? tab.borderFocus : tab.borderSubtle
                ScrollView {
                    anchors.fill: parent
                    anchors.margins: 6
                    clip: true
                    TextArea {
                        id: edPromptArea
                        color: tab.textPrimary
                        font.pixelSize: 12
                        wrapMode: TextArea.Wrap
                        background: null
                        onTextChanged: if (text !== tab.edPrompt) tab.edPrompt = text
                    }
                }
            }
        }

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 12
            rowSpacing: 8

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text { text: "Wake Aliases (comma-separated)"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox {
                    id: edAliasesField
                    placeholderText: "Optional phonetic variants (name added automatically)"
                    onTextEdited: tab.edAliases = text
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text { text: "Voice Preview Sample Line"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox {
                    id: edSampleField
                    placeholderText: "Spoken when you click Preview Voice"
                    onTextEdited: tab.edSample = text
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text { text: "Paired speech.cpp Speaker"; color: tab.textSecondary; font.pixelSize: 11 }
                ComboBox {
                    id: edSpeechVoiceBox
                    Layout.fillWidth: true
                    implicitHeight: 34
                    editable: true
                    model: tab.speechSpeakers
                    onEditTextChanged: tab.edSpeechVoice = editText
                    onActivated: tab.edSpeechVoice = currentText
                    background: Rectangle {
                        radius: 8
                        color: tab.bgInput
                        border.width: 1
                        border.color: parent.activeFocus ? tab.borderFocus : tab.borderSubtle
                    }
                    contentItem: TextInput {
                        text: edSpeechVoiceBox.editText
                        color: tab.textPrimary
                        font.pixelSize: 12
                        verticalAlignment: Text.AlignVCenter
                        leftPadding: 10
                        rightPadding: 26
                        onTextEdited: edSpeechVoiceBox.editText = text
                    }
                    indicator: Text {
                        x: edSpeechVoiceBox.width - width - 10
                        y: (edSpeechVoiceBox.height - height) / 2
                        text: "▾"
                        color: tab.textSecondary
                        font.pixelSize: 12
                    }
                    delegate: ItemDelegate {
                        required property var modelData
                        required property int index
                        width: edSpeechVoiceBox.width
                        height: 30
                        highlighted: edSpeechVoiceBox.highlightedIndex === index
                        contentItem: Text {
                            text: String(modelData)
                            color: tab.textPrimary
                            font.pixelSize: 12
                            verticalAlignment: Text.AlignVCenter
                            leftPadding: 10
                        }
                        background: Rectangle {
                            color: parent.highlighted ? tab.bgHover : "transparent"
                            radius: 6
                        }
                    }
                    popup: Popup {
                        y: edSpeechVoiceBox.height + 2
                        width: edSpeechVoiceBox.width
                        implicitHeight: Math.min(220, contentItem.implicitHeight + 8)
                        padding: 4
                        contentItem: ListView {
                            clip: true
                            implicitHeight: contentHeight
                            model: edSpeechVoiceBox.popup.visible ? edSpeechVoiceBox.delegateModel : null
                            currentIndex: edSpeechVoiceBox.highlightedIndex
                        }
                        background: Rectangle {
                            radius: 8
                            color: "#111724"
                            border.width: 1
                            border.color: tab.borderSubtle
                        }
                    }
                }
            }

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 4
                Text { text: "Voice Delivery Instructions"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox {
                    id: edSpeechInstField
                    placeholderText: "e.g. Warm, crisp, conversational"
                    onTextEdited: tab.edSpeechInst = text
                }
            }
        }

        Rectangle {
            Layout.fillWidth: true
            height: 1
            color: tab.borderSubtle
        }

        Text {
            text: "3D Bubble Design"
            color: tab.textPrimary
            font.pixelSize: 13
            font.weight: Font.DemiBold
        }

        // Quick color palette swatches
        Flow {
            Layout.fillWidth: true
            spacing: 8
            Repeater {
                model: tab.colorPresets
                delegate: Button {
                    required property var modelData
                    implicitHeight: 28
                    leftPadding: 8
                    rightPadding: 10
                    onClicked: {
                        tab.edPrimaryColor = modelData.primary
                        tab.edAccentColor = modelData.accent
                        tab.edCoreColor = modelData.core
                        tab.edSpeakingColor = modelData.speaking
                        edPrimaryField.text = modelData.primary
                        edAccentField.text = modelData.accent
                        edCoreField.text = modelData.core
                        edSpeakingField.text = modelData.speaking
                    }
                    background: Rectangle {
                        radius: 14
                        color: parent.hovered ? tab.bgHover : tab.bgInput
                        border.width: 1
                        border.color: (tab.edAccentColor.toLowerCase() === modelData.accent.toLowerCase()) ? modelData.accent : tab.borderSubtle
                    }
                    contentItem: Row {
                        spacing: 6
                        Rectangle {
                            width: 12; height: 12; radius: 6
                            anchors.verticalCenter: parent.verticalCenter
                            color: modelData.accent
                            border.width: 1
                            border.color: modelData.primary
                        }
                        Text {
                            text: modelData.name
                            color: tab.textPrimary
                            font.pixelSize: 11
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                }
            }
        }

        // Orb style selector pills
        Flow {
            Layout.fillWidth: true
            spacing: 6
            Repeater {
                model: tab.orbStyles
                delegate: Button {
                    required property var modelData
                    readonly property bool active: tab.edOrbStyle === modelData.id
                    implicitHeight: 30
                    leftPadding: 10
                    rightPadding: 10
                    text: modelData.label
                    onClicked: {
                        tab.edOrbStyle = modelData.id
                        if (modelData.id === "pure_nebula")
                            tab.edShowFace = false
                        else
                            tab.edShowFace = true
                    }
                    background: Rectangle {
                        radius: 8
                        color: active ? "#173245" : (parent.hovered ? tab.bgHover : tab.bgInput)
                        border.width: 1
                        border.color: active ? tab.accentIce : tab.borderSubtle
                    }
                    contentItem: Text {
                        text: parent.text
                        color: active ? tab.accentGlow : tab.textSecondary
                        font.pixelSize: 11
                        font.weight: active ? Font.DemiBold : Font.Normal
                        verticalAlignment: Text.AlignVCenter
                    }
                }
            }
        }

        GridLayout {
            Layout.fillWidth: true
            columns: 4
            columnSpacing: 10
            rowSpacing: 6

            ColumnLayout {
                Layout.fillWidth: true
                spacing: 3
                Text { text: "Face / Primary"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox { id: edPrimaryField; onTextEdited: tab.edPrimaryColor = text }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 3
                Text { text: "Stardust / Accent"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox { id: edAccentField; onTextEdited: tab.edAccentColor = text }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 3
                Text { text: "Interior Core"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox { id: edCoreField; onTextEdited: tab.edCoreColor = text }
            }
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 3
                Text { text: "Speaking Glow"; color: tab.textSecondary; font.pixelSize: 11 }
                InputBox { id: edSpeakingField; onTextEdited: tab.edSpeakingColor = text }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 16

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Text { text: "Motion " + tab.edMotionScale.toFixed(2) + "×"; color: tab.textSecondary; font.pixelSize: 11; Layout.preferredWidth: 84 }
                Slider {
                    Layout.fillWidth: true
                    from: 0.5; to: 1.6; stepSize: 0.05
                    value: tab.edMotionScale
                    onMoved: tab.edMotionScale = Math.round(value * 20) / 20
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                Text { text: "Rim Glow " + tab.edRimGlow.toFixed(2) + "×"; color: tab.textSecondary; font.pixelSize: 11; Layout.preferredWidth: 92 }
                Slider {
                    Layout.fillWidth: true
                    from: 0.4; to: 1.8; stepSize: 0.05
                    value: tab.edRimGlow
                    onMoved: tab.edRimGlow = Math.round(value * 20) / 20
                }
            }

            CheckBox {
                text: "3D Face"
                enabled: tab.edOrbStyle !== "pure_nebula"
                checked: tab.edOrbStyle === "pure_nebula" ? false : tab.edShowFace
                onToggled: tab.edShowFace = checked
                contentItem: Text {
                    text: parent.text
                    color: parent.enabled ? tab.textPrimary : "#5c708a"
                    font.pixelSize: 12
                    leftPadding: parent.indicator.width + 6
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }

        Text {
            visible: tab.editorError !== ""
            text: tab.editorError
            color: tab.dangerSoft
            font.pixelSize: 12
        }

        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Item { Layout.fillWidth: true }
            Button {
                text: "Cancel"
                implicitHeight: 32
                leftPadding: 14; rightPadding: 14
                onClicked: { tab.editorOpen = false; tab.editorError = "" }
                background: Rectangle {
                    radius: 8
                    color: parent.hovered ? tab.bgHover : tab.bgInput
                    border.width: 1
                    border.color: tab.borderSubtle
                }
                contentItem: Text {
                    text: parent.text
                    color: tab.textSecondary
                    font.pixelSize: 12
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
            Button {
                text: "Save Custom Persona"
                implicitHeight: 32
                leftPadding: 16; rightPadding: 16
                onClicked: tab.saveEditorPersona()
                background: Rectangle {
                    radius: 8
                    color: parent.hovered ? "#255770" : "#1b4459"
                    border.width: 1
                    border.color: tab.accentIce
                }
                contentItem: Text {
                    text: parent.text
                    color: tab.accentGlow
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
    }

    // 3. Persona Gallery Card
    CardBox {
        title: "Personas"
        subtitle: "Each persona has her own personality, 3D bubble design, wake name, and optional voice. All personas share your persistent memory."

        GridLayout {
            Layout.fillWidth: true
            columns: 2
            columnSpacing: 10
            rowSpacing: 10

            Repeater {
                model: tab.personas
                delegate: Rectangle {
                    id: pCard
                    required property var modelData
                    readonly property bool isSelected: modelData && modelData.id === tab.selectedPersonaId
                    readonly property var bInfo: (modelData && modelData.bubble) ? modelData.bubble : ({})
                    readonly property color cardAccent: bInfo.accent_color || tab.accentIce
                    readonly property color cardPrimary: bInfo.primary_color || "#dce6f2"
                    readonly property color cardCore: bInfo.core_color || "#0c1320"

                    Layout.fillWidth: true
                    implicitHeight: cardCol.implicitHeight + 24
                    radius: 11
                    color: isSelected ? "#152334" : (cardHover.containsMouse ? "#151f2f" : tab.bgInput)
                    border.width: isSelected ? 1.5 : 1
                    border.color: isSelected ? cardAccent : tab.borderSubtle

                    MouseArea {
                        id: cardHover
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            tab.editorOpen = false
                            tab.personaSelected(pCard.modelData)
                        }
                    }

                    ColumnLayout {
                        id: cardCol
                        anchors.left: parent.left
                        anchors.right: parent.right
                        anchors.top: parent.top
                        anchors.margins: 12
                        spacing: 6

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 10

                            // Mini silhouette badge matching each persona's real 3D form
                            Rectangle {
                                implicitWidth: 38
                                implicitHeight: 38
                                radius: 10
                                color: "#080c13"
                                border.width: 1
                                border.color: pCard.isSelected ? pCard.cardAccent : tab.borderSubtle
                                clip: true

                                FaceCloud {
                                    anchors.fill: parent
                                    orbRadius: 14
                                    tint: pCard.cardPrimary
                                    accentTint: pCard.cardAccent
                                    coreTint: pCard.cardCore
                                    orbStyle: pCard.bInfo.orb_style || "stardust_face"
                                    rimGlow: Number(pCard.bInfo.rim_glow || 1.0)
                                    showFace: pCard.bInfo.show_face !== false
                                    phase: 1.4
                                    spin: 0.6
                                    gather: 1.0
                                    brightness: 0.96
                                }
                            }

                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 1
                                RowLayout {
                                    spacing: 6
                                    Text {
                                        text: pCard.modelData ? pCard.modelData.name : ""
                                        color: tab.textPrimary
                                        font.pixelSize: 14
                                        font.weight: Font.DemiBold
                                    }
                                    Rectangle {
                                        visible: pCard.isSelected
                                        radius: 7
                                        implicitHeight: 16
                                        implicitWidth: 46
                                        color: "#163845"
                                        border.width: 1
                                        border.color: pCard.cardAccent
                                        Text {
                                            anchors.centerIn: parent
                                            text: "ACTIVE"
                                            color: tab.accentGlow
                                            font.pixelSize: 9
                                            font.weight: Font.Bold
                                        }
                                    }
                                }
                                Text {
                                    text: pCard.modelData ? pCard.modelData.archetype : ""
                                    color: pCard.cardAccent
                                    font.pixelSize: 11
                                    font.weight: Font.Medium
                                }
                            }
                        }

                        Text {
                            text: pCard.modelData ? pCard.modelData.tagline : ""
                            color: tab.textSecondary
                            font.pixelSize: 11
                            wrapMode: Text.WordWrap
                            maximumLineCount: 2
                            elide: Text.ElideRight
                            Layout.fillWidth: true
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6

                            Text {
                                Layout.fillWidth: true
                                text: (pCard.bInfo.orb_style_label || "Stardust") + " • " + (pCard.modelData ? pCard.modelData.speech_voice : "")
                                color: "#6f86a3"
                                font.pixelSize: 10
                                elide: Text.ElideRight
                            }

                            Button {
                                visible: pCard.modelData && !pCard.modelData.builtin
                                text: "Edit"
                                implicitHeight: 22
                                leftPadding: 8; rightPadding: 8
                                onClicked: tab.openEditEditor(pCard.modelData)
                                background: Rectangle {
                                    radius: 6
                                    color: parent.hovered ? tab.bgHover : "#141d2c"
                                    border.width: 1
                                    border.color: tab.borderSubtle
                                }
                                contentItem: Text {
                                    text: parent.text
                                    color: tab.accentIce
                                    font.pixelSize: 10
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }

                            Button {
                                visible: pCard.modelData && !pCard.modelData.builtin
                                text: "Delete"
                                implicitHeight: 22
                                leftPadding: 8; rightPadding: 8
                                onClicked: tab.deletePersona(pCard.modelData.id, pCard.modelData.name)
                                background: Rectangle {
                                    radius: 6
                                    color: parent.hovered ? "#381c26" : "#22141c"
                                    border.width: 1
                                    border.color: "#5c3040"
                                }
                                contentItem: Text {
                                    text: parent.text
                                    color: tab.dangerSoft
                                    font.pixelSize: 10
                                    horizontalAlignment: Text.AlignHCenter
                                    verticalAlignment: Text.AlignVCenter
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Voice Pairing Toggle Card
    CardBox {
        title: "Voice Pairing"
        subtitle: "Control whether switching personas automatically switches her voice speaker & delivery instructions."

        RowLayout {
            Layout.fillWidth: true
            spacing: 12
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 2
                Text {
                    text: "Apply persona's default voice when switching"
                    color: tab.textPrimary
                    font.pixelSize: 13
                    font.weight: Font.Medium
                }
                Text {
                    text: tab.personaAutoVoice
                          ? "Switching personas updates Voice & Audio to her paired speaker & speaking style. Manual edits in Voice & Audio still work anytime."
                          : "Manual voice lock active — switching personas changes her personality & 3D bubble only."
                    color: tab.textSecondary
                    font.pixelSize: 11
                    wrapMode: Text.WordWrap
                    Layout.fillWidth: true
                }
            }
            Switch {
                checked: tab.personaAutoVoice
                onToggled: tab.styleValueUpdated("persona_auto_voice", checked)
            }
        }
    }

    // 5. Composable Personality & Style Dials Card
    CardBox {
        title: "Conversational Style Dials"
        subtitle: "Fine-tune how the active persona responds. Click Save & Apply to hot-reload live with zero restart."

        PillSegment {
            label: "Response Length"
            currentValue: tab.styleVerbosity
            options: [
                { "value": "concise", "label": "Concise (1 sent.)" },
                { "value": "balanced", "label": "Balanced (1–3)" },
                { "value": "detailed", "label": "Detailed (2–4)" }
            ]
            onPicked: (val) => tab.styleValueUpdated("style_verbosity", val)
        }

        PillSegment {
            label: "Warmth"
            currentValue: tab.styleWarmth
            options: [
                { "value": "cool", "label": "Cool" },
                { "value": "balanced", "label": "Balanced" },
                { "value": "warm", "label": "Warm" }
            ]
            onPicked: (val) => tab.styleValueUpdated("style_warmth", val)
        }

        PillSegment {
            label: "Humor"
            currentValue: tab.styleHumor
            options: [
                { "value": "serious", "label": "Serious" },
                { "value": "dry_wit", "label": "Dry Wit" },
                { "value": "playful", "label": "Playful" }
            ]
            onPicked: (val) => tab.styleValueUpdated("style_humor", val)
        }

        PillSegment {
            label: "Directness"
            currentValue: tab.styleDirectness
            options: [
                { "value": "gentle", "label": "Gentle" },
                { "value": "balanced", "label": "Balanced" },
                { "value": "direct", "label": "Direct" }
            ]
            onPicked: (val) => tab.styleValueUpdated("style_directness", val)
        }

        RowLayout {
            Layout.fillWidth: true
            Item { Layout.fillWidth: true }
            Button {
                text: "Reset Dials to Persona Defaults"
                visible: tab.selectedPersona !== null
                implicitHeight: 28
                leftPadding: 12; rightPadding: 12
                onClicked: {
                    if (tab.selectedPersona)
                        tab.resetDialsRequested(tab.selectedPersona)
                }
                background: Rectangle {
                    radius: 8
                    color: parent.hovered ? tab.bgHover : tab.bgInput
                    border.width: 1
                    border.color: tab.borderSubtle
                }
                contentItem: Text {
                    text: parent.text
                    color: tab.textSecondary
                    font.pixelSize: 11
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }
    }

    // 6. Custom Style Notes & Effective Prompt Inspector Card
    CardBox {
        title: "Custom Style Instructions"
        subtitle: "Optional personal preferences (e.g. how to address you, tone habits). Core honesty, memory, and safety guardrails always remain enforced."

        Rectangle {
            Layout.fillWidth: true
            implicitHeight: 74
            radius: 8
            color: tab.bgInput
            border.width: 1
            border.color: customNotesArea.activeFocus ? tab.borderFocus : tab.borderSubtle
            ScrollView {
                anchors.fill: parent
                anchors.margins: 6
                clip: true
                TextArea {
                    id: customNotesArea
                    placeholderText: "e.g. Call me Quinton. Keep replies crisp when I'm debugging."
                    placeholderTextColor: "#5c708a"
                    color: tab.textPrimary
                    font.pixelSize: 12
                    wrapMode: TextArea.Wrap
                    background: null
                    Component.onCompleted: text = tab.styleCustomInstructions
                    onTextChanged: {
                        const clipped = text.length > 600 ? text.slice(0, 600) : text
                        if (clipped !== text) {
                            text = clipped
                            return
                        }
                        if (clipped !== tab.styleCustomInstructions)
                            tab.styleValueUpdated("style_custom_instructions", clipped)
                    }
                    Connections {
                        target: tab
                        function onStyleCustomInstructionsChanged() {
                            if (customNotesArea.text !== tab.styleCustomInstructions)
                                customNotesArea.text = tab.styleCustomInstructions
                        }
                    }
                }
            }
        }

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: tab.styleCustomInstructions.length + " / 600 characters"
                color: tab.styleCustomInstructions.length >= 560 ? "#ebd39b" : "#5f7491"
                font.pixelSize: 11
            }
            Item { Layout.fillWidth: true }
            Button {
                text: tab.showPromptPreview ? "Hide Effective Prompt ▲" : "Inspect Effective Prompt ▼"
                implicitHeight: 26
                leftPadding: 10; rightPadding: 10
                onClicked: {
                    tab.showPromptPreview = !tab.showPromptPreview
                    if (tab.showPromptPreview)
                        tab.refreshPromptPreview()
                }
                background: Rectangle {
                    radius: 7
                    color: parent.hovered ? tab.bgHover : tab.bgInput
                    border.width: 1
                    border.color: tab.borderSubtle
                }
                contentItem: Text {
                    text: parent.text
                    color: tab.accentIce
                    font.pixelSize: 11
                    horizontalAlignment: Text.AlignHCenter
                    verticalAlignment: Text.AlignVCenter
                }
            }
        }

        Rectangle {
            visible: tab.showPromptPreview
            Layout.fillWidth: true
            implicitHeight: previewTxt.implicitHeight + 20
            radius: 8
            color: "#090e17"
            border.width: 1
            border.color: tab.borderSubtle
            Text {
                id: previewTxt
                anchors.fill: parent
                anchors.margins: 10
                text: tab.promptPreviewText
                color: tab.textSecondary
                font.pixelSize: 11
                font.family: "monospace"
                wrapMode: Text.WordWrap
            }
        }
    }
}
