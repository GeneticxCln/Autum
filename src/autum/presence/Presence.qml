// Autum's presence (WP4): a 3D stippled face suspended inside a frosted
// stardust orb, draggable anywhere on screen with a right-click menu for
// Hands-Free mode and Settings.
// Every visual follows `presence`, which only reflects runtime events.
//
// The state changes how the face and surrounding stardust shell behave:
//   idle       pure silver-ice, slow orbit, gentle breathing head sway
//   listening  cool ice-cyan, gathered inward, attentive forward gaze
//   thinking   silver-violet, swirling stardust bands, subtle crown wave
//   speaking   luminous silver-blue, articulated jaw + outward stardust burst
// Indicators are part of the orb: a warm edge aura while the mic is open,
// muted grey with a lower-right gap while muted, and a cool cyan-teal outer
// halo + attentive eye sheen while observing an image, document, window, or screen.
import QtQuick
import QtQuick.Window
import QtQuick.Controls.Basic
import Autum 1.0

Window {
    id: win
    // Keep the physical pixel size consistent between unscaled X11/XWayland
    // and native Wayland HiDPI (e.g. 1.5x scale on 4K).
    readonly property real px: 1 / Math.max(1, Screen.devicePixelRatio)
    readonly property int size: Math.round(300 * px)   // orb diameter at rest, in physical pixels
    readonly property int pad: Math.round(size * 0.25) // room for voice burst & edge auras
    readonly property int margin: Math.round(24 * px)
    property int marginRight: margin - pad
    property int marginBottom: margin - pad
    width: size + 2 * pad
    height: width
    x: Screen.virtualX + Screen.desktopAvailableWidth - width - marginRight
    y: Screen.virtualY + Screen.desktopAvailableHeight - height - marginBottom
    visible: false  // shown by __main__.py
    title: "Autum"
    color: "transparent"
    flags: Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.WindowDoesNotAcceptFocus

    function clampMarginRight(val) {
        const minM = -pad
        const availW = Screen.desktopAvailableWidth > size ? Screen.desktopAvailableWidth : (Screen.width > size ? Screen.width : 3840)
        const maxM = Math.max(minM, availW - size - pad)
        return Math.max(minM, Math.min(maxM, Math.round(val)))
    }

    function clampMarginBottom(val) {
        const minM = -pad
        const availH = Screen.desktopAvailableHeight > size ? Screen.desktopAvailableHeight : (Screen.height > size ? Screen.height : 2160)
        const maxM = Math.max(minM, availH - size - pad)
        return Math.max(minM, Math.min(maxM, Math.round(val)))
    }

    function resetOrbPosition() {
        marginRight = margin - pad
        marginBottom = margin - pad
        if (typeof settingsBridge !== "undefined" && settingsBridge)
            settingsBridge.resetPosition()
    }

    Component.onCompleted: {
        if (typeof settingsBridge !== "undefined" && settingsBridge) {
            const pos = settingsBridge.loadPosition()
            if (pos && pos.saved) {
                marginRight = clampMarginRight(pos.margin_right)
                marginBottom = clampMarginBottom(pos.margin_bottom)
            }
            if (typeof settingsBridge.activePersona === "function") {
                const cur = settingsBridge.activePersona()
                if (cur && cur.bubble)
                    win.localPersona = cur
            }
            if (typeof settingsBridge.listPersonas === "function")
                win.availablePersonas = settingsBridge.listPersonas() || []
        }
    }

    property var localPersona: null
    property var availablePersonas: []
    readonly property string activePersonaName: (presence && presence.connected && presence.personaName)
                                                ? presence.personaName
                                                : (localPersona && localPersona.name
                                                   ? localPersona.name
                                                   : ((presence && presence.personaName) ? presence.personaName : "Autum"))
    readonly property string activePersonaId: (presence && presence.connected && presence.personaId)
                                              ? presence.personaId
                                              : (localPersona && localPersona.id
                                                 ? localPersona.id
                                                 : ((presence && presence.personaId) ? presence.personaId : "autum"))
    readonly property var activeBubble: (presence && presence.connected && presence.bubbleDesign && presence.bubbleDesign.orb_style)
                                        ? presence.bubbleDesign
                                        : (localPersona && localPersona.bubble
                                           ? localPersona.bubble
                                           : ((presence && presence.bubbleDesign && presence.bubbleDesign.orb_style)
                                              ? presence.bubbleDesign
                                              : ({
                                                  "orb_style": "stardust_face",
                                                  "primary_color": "#dce6f2",
                                                  "accent_color": "#7cc7e8",
                                                  "core_color": "#0c1320",
                                                  "speaking_color": "#d8ecff",
                                                  "motion_scale": 1.0,
                                                  "rim_glow": 1.0,
                                                  "show_face": true
                                              })))

    readonly property string st: presence.connected ? presence.state : "offline"
    readonly property bool busy: st === "processing" || st === "thinking" || st === "loading"
    readonly property bool hearing: st === "listening" || st === "speech_detected"
    readonly property bool speaking: st === "speaking"
    readonly property bool micOpen: presence.connected && presence.microphone === "open"
    readonly property bool muted: presence.connected && presence.microphone === "muted"
    readonly property bool observing: presence.connected && presence.observation !== "none"
    readonly property real radius: size / 2

    // Per-persona dual-tone palette with clear state legibility (muted/error/approval/speaking).
    readonly property color personaPrimary: activeBubble.primary_color || "#dce6f2"
    readonly property color personaAccent: activeBubble.accent_color || "#7cc7e8"
    readonly property color personaCore: activeBubble.core_color || "#0c1320"
    readonly property color personaSpeaking: activeBubble.speaking_color || "#d8ecff"
    readonly property string personaOrbStyle: activeBubble.orb_style || "stardust_face"
    readonly property real personaMotionScale: Number(activeBubble.motion_scale || 1.0)
    readonly property real personaRimGlow: Number(activeBubble.rim_glow || 1.0)
    readonly property bool personaShowFace: activeBubble.show_face !== false

    property color tint: muted
                         ? "#8c93a3"
                         : presence.error !== ""
                           ? "#e094a0"
                           : st === "offline"
                             ? "#6a7385"
                             : st === "loading"
                               ? "#9aa8bc"
                               : st === "waiting_for_approval"
                                 ? "#ebd39b"
                                 : st === "interrupted"
                                   ? "#e6bfa0"
                                   : st === "speaking"
                                     ? personaSpeaking
                                     : st === "speech_detected"
                                       ? Qt.tint(personaPrimary, "#38b4f0dc")
                                       : st === "thinking" || st === "processing"
                                         ? Qt.tint(personaPrimary, "#30c9c2f0")
                                         : personaPrimary
    property color accentTint: muted
                               ? "#70788a"
                               : presence.error !== ""
                                 ? "#d96b7e"
                                 : st === "offline"
                                   ? "#525b6e"
                                   : st === "waiting_for_approval"
                                     ? "#ebd39b"
                                     : personaAccent
    property color coreTint: st === "offline" ? "#0b0e16" : personaCore
    property real rimGlow: personaRimGlow
    Behavior on tint { ColorAnimation { duration: 420 } }
    Behavior on accentTint { ColorAnimation { duration: 420 } }
    Behavior on coreTint { ColorAnimation { duration: 420 } }
    Behavior on rimGlow { NumberAnimation { duration: 420; easing.type: Easing.InOutQuad } }

    // Motion parameters; each eases smoothly when the state or persona changes.
    property real loose: hearing ? 0.04 : busy ? 0.08 : speaking ? 0.06 : st === "offline" ? 0.04 : 0.12
    property real spinSpeed: (busy ? 1.5 : hearing ? 0.42 : st === "offline" ? 0.05 : 0.20) * personaMotionScale
    property real swirlSpeed: (busy ? 2.1 : 0.0) * personaMotionScale
    property real gather: hearing ? 0.92 : st === "interrupted" ? 0.86 : 1.0
    property real brightness: st === "offline" ? 0.48 : muted ? 0.74 : hearing || speaking ? 1.0 : 0.94
    property real warmth: micOpen ? 0.65 : 0.0
    property real observeGlow: observing ? 0.75 : 0.0
    property real gap: muted ? 1.0 : 0.0
    Behavior on loose { NumberAnimation { duration: 600; easing.type: Easing.InOutQuad } }
    Behavior on spinSpeed { NumberAnimation { duration: 800; easing.type: Easing.InOutQuad } }
    Behavior on swirlSpeed { NumberAnimation { duration: 800; easing.type: Easing.InOutQuad } }
    Behavior on gather { NumberAnimation { duration: 350; easing.type: Easing.OutBack } }
    Behavior on brightness { NumberAnimation { duration: 400 } }
    Behavior on warmth { NumberAnimation { duration: 250 } }
    Behavior on observeGlow { NumberAnimation { duration: 300 } }
    Behavior on gap { NumberAnimation { duration: 400 } }

    property real voice: presence.level
    Behavior on voice { SmoothedAnimation { velocity: 3.5 } }
    property real mouthOpen: presence.mouthOpen
    Behavior on mouthOpen { SmoothedAnimation { velocity: 6.5 } }
    property real mouthSpread: presence.mouthSpread
    Behavior on mouthSpread { SmoothedAnimation { velocity: 6.5 } }
    property real mouthRound: presence.mouthRound
    Behavior on mouthRound { SmoothedAnimation { velocity: 6.5 } }

    // Time-driven phases updated at 30 Hz (also commits smooth drag moves per frame).
    property real spin: 0
    property real swirl: 0
    property real phase: 0
    property real lastTick: Date.now()
    Timer {
        interval: (win.st === "idle" && !talkArea.hoveringOrb && !talkArea.dragging && !win.observing && !win.micOpen) ? 50 : 33
        running: win.visible && win.visibility !== Window.Minimized
        repeat: true
        onTriggered: {
            const now = Date.now()
            const dt = Math.min((now - win.lastTick) / 1000, 0.1)
            win.lastTick = now
            win.spin += win.spinSpeed * dt
            win.swirl += win.swirlSpeed * dt
            win.phase += dt
            if (talkArea.dragging && talkArea.hasDragDelta && !talkArea.awaitingCommit) {
                const dx = Math.round(talkArea.curX - talkArea.pressX)
                const dy = Math.round(talkArea.curY - talkArea.pressY)
                talkArea.hasDragDelta = false
                if (dx !== 0 || dy !== 0) {
                    const oldMR = win.marginRight
                    const oldMB = win.marginBottom
                    const newMR = win.clampMarginRight(oldMR - dx)
                    const newMB = win.clampMarginBottom(oldMB - dy)
                    const appliedDx = oldMR - newMR
                    const appliedDy = oldMB - newMB
                    if (appliedDx !== 0 || appliedDy !== 0) {
                        talkArea.awaitingCommit = true
                        win.marginRight = newMR
                        win.marginBottom = newMB
                    }
                    // Keep anchor synced when clamped against a screen edge so reversing never jumps.
                    talkArea.pressX = Math.max(0, Math.min(win.width, talkArea.pressX + (dx - appliedDx)))
                    talkArea.pressY = Math.max(0, Math.min(win.height, talkArea.pressY + (dy - appliedDy)))
                    talkArea.curX = talkArea.pressX
                    talkArea.curY = talkArea.pressY
                }
            }
            faceCloud.redraw()
        }
    }

    Connections {
        target: win
        function onFrameSwapped() {
            if (talkArea.awaitingCommit) {
                talkArea.awaitingCommit = false
                talkArea.hasDragDelta = false
            }
        }
    }

    FaceCloud {
        id: faceCloud
        anchors.fill: parent
        orbRadius: win.radius
        tint: win.tint
        accentTint: win.accentTint
        coreTint: win.coreTint
        orbStyle: win.personaOrbStyle
        rimGlow: win.rimGlow
        showFace: win.personaShowFace
        voice: win.voice
        mouthOpen: win.mouthOpen
        mouthSpread: win.mouthSpread
        mouthRound: win.mouthRound
        spin: win.spin
        swirl: win.swirl
        phase: win.phase
        gather: win.gather
        loose: win.loose
        brightness: win.brightness
        gap: win.gap
        warmth: win.warmth
        observeGlow: win.observeGlow
        speaking: win.speaking
        hearing: win.hearing
        busy: win.busy
        observing: win.observing
        lookX: talkArea.lookX
        lookY: talkArea.lookY
        hovering: talkArea.hoveringOrb && !talkArea.dragging
    }

    Timer {
        id: dragGraceTalkTimer
        interval: 140
        repeat: false
        onTriggered: {
            if (talkArea.leftHeld && !talkArea.dragging && !talkArea.talking) {
                talkArea.talking = true
                talkArea.talkLocked = true
                presence.talkStart()
            }
        }
    }

    Timer {
        id: talkLockTimer
        interval: 220
        repeat: false
        onTriggered: {
            if (talkArea.leftHeld && talkArea.talking && !talkArea.dragging)
                talkArea.talkLocked = true
        }
    }

    Timer {
        id: tapTalkTimer
        interval: 22000
        repeat: false
        onTriggered: {
            if (talkArea.tapTalking) {
                talkArea.tapTalking = false
                presence.talkFinish()
            }
        }
    }

    onStChanged: {
        if (st !== "speech_detected" && st !== "listening" && talkArea.tapTalking && !talkArea.leftHeld) {
            tapTalkTimer.stop()
            talkArea.tapTalking = false
        }
    }

    // Left-drag moves the orb anywhere on screen; holding talks immediately at
    // 0 ms when idle (or after a brief 140 ms drag grace window while Autum is
    // speaking so dragging the orb out of the way never interrupts her reply).
    // Once held for 220 ms without dragging, talk hold locks so hand movement
    // while speaking never aborts the utterance; a quick single tap (< 240 ms)
    // keeps recording for 3 s (or until tapped again).
    MouseArea {
        id: talkArea
        anchors.fill: parent
        hoverEnabled: true
        acceptedButtons: Qt.LeftButton | Qt.RightButton
        cursorShape: dragging ? Qt.ClosedHandCursor : (hoveringOrb ? Qt.OpenHandCursor : Qt.ArrowCursor)
        property real lookX: 0
        property real lookY: 0
        property bool hoveringOrb: false
        property bool leftHeld: false
        property bool dragging: false
        property bool talking: false
        property bool talkLocked: false
        property bool tapTalking: false
        property bool finishTapOnRelease: false
        property real pressTimeMs: 0
        property bool hasDragDelta: false
        property bool awaitingCommit: false
        property real pressX: 0
        property real pressY: 0
        property real curX: 0
        property real curY: 0

        onPositionChanged: (mouse) => {
            const dx = (mouse.x - width / 2) / win.radius
            const dy = (mouse.y - height / 2) / win.radius
            hoveringOrb = Math.sqrt(dx * dx + dy * dy) <= 1.15
            if (hoveringOrb && !dragging) {
                lookX = Math.max(-1, Math.min(1, dx))
                lookY = Math.max(-1, Math.min(1, dy))
            }
            if (leftHeld) {
                if (awaitingCommit)
                    return
                curX = mouse.x
                curY = mouse.y
                if (!dragging && !talkLocked) {
                    const moveDist = Math.hypot(mouse.x - pressX, mouse.y - pressY)
                    const dragThreshold = talking ? 18 : 8
                    if (moveDist >= dragThreshold) {
                        dragGraceTalkTimer.stop()
                        talkLockTimer.stop()
                        tapTalkTimer.stop()
                        tapTalking = false
                        finishTapOnRelease = false
                        dragging = true
                        if (talking) {
                            talking = false
                            presence.talkAbort()
                        }
                    }
                }
                if (dragging)
                    hasDragDelta = true
            }
        }
        onExited: hoveringOrb = false
        onPressed: (mouse) => {
            const dx = mouse.x - width / 2, dy = mouse.y - height / 2
            if (Math.sqrt(dx * dx + dy * dy) > win.radius * 1.05) {
                mouse.accepted = false
                return
            }
            if (mouse.button === Qt.RightButton) {
                contextMenu.popup(mouse.x, mouse.y)
                return
            }
            pressX = mouse.x
            pressY = mouse.y
            curX = mouse.x
            curY = mouse.y
            pressTimeMs = Date.now()
            hasDragDelta = false
            awaitingCommit = false
            leftHeld = true
            dragging = false
            talkLocked = false
            finishTapOnRelease = false
            if (tapTalking) {
                tapTalkTimer.stop()
                tapTalking = false
                talking = false
                finishTapOnRelease = true
                presence.talkFinish()
                return
            }
            // In push_to_talk mode (or when answering an approval prompt):
            // - At rest, start recording at 0 ms so the first syllable is never clipped.
            // - While speaking/busy, use a 140 ms drag grace window so dragging the orb
            //   out of the way never interrupts Autum's reply or opens the microphone.
            if (win.st !== "loading" && (presence.mode === "push_to_talk" || win.st === "waiting_for_approval")) {
                if (win.speaking || win.busy) {
                    talking = false
                    dragGraceTalkTimer.restart()
                } else {
                    talking = true
                    talkLockTimer.restart()
                    presence.talkStart()
                }
            } else {
                talking = false
            }
        }
        onReleased: (mouse) => {
            if (mouse.button !== Qt.LeftButton)
                return
            dragGraceTalkTimer.stop()
            talkLockTimer.stop()
            const heldMs = Date.now() - pressTimeMs
            if (dragging) {
                if (hasDragDelta && !awaitingCommit) {
                    const dx = Math.round(curX - pressX)
                    const dy = Math.round(curY - pressY)
                    if (dx !== 0 || dy !== 0) {
                        win.marginRight = win.clampMarginRight(win.marginRight - dx)
                        win.marginBottom = win.clampMarginBottom(win.marginBottom - dy)
                    }
                }
                if (typeof settingsBridge !== "undefined" && settingsBridge)
                    settingsBridge.savePosition(win.marginRight, win.marginBottom)
            } else if (finishTapOnRelease) {
                finishTapOnRelease = false
            } else if (talking) {
                if (heldMs < 240) {
                    tapTalking = true
                    tapTalkTimer.restart()
                    presence.talkAutoFinish()
                } else {
                    presence.talkFinish()
                }
            } else if ((win.speaking || win.busy) && win.st !== "loading") {
                presence.stopSpeaking()
            }
            leftHeld = false
            dragging = false
            talking = false
            talkLocked = false
            hasDragDelta = false
            awaitingCommit = false
        }
        onCanceled: {
            dragGraceTalkTimer.stop()
            talkLockTimer.stop()
            tapTalkTimer.stop()
            tapTalking = false
            finishTapOnRelease = false
            if (talking)
                presence.talkAbort()
            leftHeld = false
            dragging = false
            talking = false
            talkLocked = false
            hasDragDelta = false
            awaitingCommit = false
        }
    }

    // Floating dark-glass context menu (Popup.Window escapes the circular orb mask)
    Menu {
        id: contextMenu
        popupType: Popup.Window
        width: 248
        padding: 6

        function switchMode(targetMode) {
            if (typeof settingsBridge !== "undefined" && settingsBridge)
                settingsBridge.setModeAndPersist(targetMode)
            else
                presence.setMode(targetMode)
        }

        function switchControlMode(targetMode) {
            if (typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.setControlModeAndPersist === "function")
                settingsBridge.setControlModeAndPersist(targetMode)
            else
                presence.setControlMode(targetMode)
        }

        background: Rectangle {
            color: "#101724"
            radius: 12
            border.width: 1
            border.color: "#26354d"
        }

        // Style default submenu trigger delegates (such as Persona submenu) on dark glass
        delegate: MenuItem {
            id: defaultMi
            implicitWidth: 236
            implicitHeight: 36
            leftPadding: 12
            rightPadding: 12
            arrow: Text {
                x: parent.width - width - 10
                y: (parent.height - height) / 2
                visible: defaultMi.subMenu
                text: "▸"
                color: "#8ea3be"
                font.pixelSize: 12
            }
            contentItem: Text {
                text: defaultMi.text
                color: defaultMi.enabled ? "#e6eef8" : "#5c708a"
                font.pixelSize: 13
                verticalAlignment: Text.AlignVCenter
                elide: Text.ElideRight
                rightPadding: defaultMi.subMenu ? 16 : 0
            }
            background: Rectangle {
                radius: 8
                color: defaultMi.highlighted && defaultMi.enabled ? "#1b283c" : "transparent"
            }
        }

        component StyledMenuItem: MenuItem {
            id: mi
            property string badge: ""
            property bool badgeActive: false
            implicitHeight: 36
            leftPadding: 12
            rightPadding: 12
            background: Rectangle {
                radius: 8
                color: mi.highlighted && mi.enabled ? "#1b283c" : "transparent"
            }
            contentItem: Row {
                spacing: 8
                Text {
                    text: mi.text
                    color: mi.enabled ? "#e6eef8" : "#5c708a"
                    font.pixelSize: 13
                    anchors.verticalCenter: parent.verticalCenter
                    width: mi.width - 24 - (mi.badge !== "" ? 50 : 0)
                    elide: Text.ElideRight
                }
                Rectangle {
                    visible: mi.badge !== ""
                    width: 42
                    height: 20
                    radius: 10
                    anchors.verticalCenter: parent.verticalCenter
                    color: mi.badgeActive ? "#1d4f60" : "#182132"
                    border.width: 1
                    border.color: mi.badgeActive ? "#7cc7e8" : "#2c3d57"
                    Text {
                        anchors.centerIn: parent
                        text: mi.badge
                        color: mi.badgeActive ? "#b4f0dc" : "#8ea3be"
                        font.pixelSize: 10
                        font.weight: Font.DemiBold
                    }
                }
            }
        }

        StyledMenuItem {
            text: "Push-to-Talk (Mouse)"
            badge: presence.mode === "push_to_talk" ? "ON" : ""
            badgeActive: presence.mode === "push_to_talk"
            onTriggered: contextMenu.switchMode("push_to_talk")
        }

        StyledMenuItem {
            text: "Wake Word (\"" + win.activePersonaName + "\")"
            badge: presence.mode === "wake_word" ? "ON" : ""
            badgeActive: presence.mode === "wake_word"
            onTriggered: contextMenu.switchMode("wake_word")
        }

        StyledMenuItem {
            text: "Hands-Free"
            badge: presence.mode === "hands_free" ? "ON" : ""
            badgeActive: presence.mode === "hands_free"
            onTriggered: contextMenu.switchMode("hands_free")
        }

        MenuSeparator {
            padding: 4
            contentItem: Rectangle {
                implicitHeight: 1
                color: "#223047"
            }
        }

        Menu {
            id: personaSubMenu
            popupType: Popup.Window
            title: "Persona (" + win.activePersonaName + ")"
            implicitWidth: 210
            padding: 6
            onAboutToShow: {
                if (typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.listPersonas === "function")
                    win.availablePersonas = settingsBridge.listPersonas() || []
            }
            background: Rectangle {
                radius: 12
                color: "#111724"
                border.width: 1
                border.color: "#2a3952"
            }
            Instantiator {
                id: personaInstantiator
                model: win.availablePersonas
                onObjectAdded: (index, object) => personaSubMenu.insertItem(index, object)
                onObjectRemoved: (index, object) => personaSubMenu.removeItem(object)
                delegate: MenuItem {
                    id: pmi
                    required property var modelData
                    readonly property bool isActive: modelData && modelData.id === win.activePersonaId
                    implicitHeight: 34
                    leftPadding: 10
                    rightPadding: 10
                    background: Rectangle {
                        radius: 8
                        color: pmi.highlighted ? "#1b283c" : "transparent"
                    }
                    contentItem: Row {
                        spacing: 8
                        Rectangle {
                            width: 10
                            height: 10
                            radius: 5
                            anchors.verticalCenter: parent.verticalCenter
                            color: (pmi.modelData && pmi.modelData.bubble && pmi.modelData.bubble.accent_color) ? pmi.modelData.bubble.accent_color : "#7cc7e8"
                            border.width: 1
                            border.color: (pmi.modelData && pmi.modelData.bubble && pmi.modelData.bubble.primary_color) ? pmi.modelData.bubble.primary_color : "#dce6f2"
                        }
                        Text {
                            text: pmi.modelData ? pmi.modelData.name : ""
                            color: "#e6eef8"
                            font.pixelSize: 13
                            font.weight: pmi.isActive ? Font.DemiBold : Font.Normal
                            anchors.verticalCenter: parent.verticalCenter
                            width: pmi.width - 78
                            elide: Text.ElideRight
                        }
                        Rectangle {
                            visible: pmi.isActive
                            width: 34
                            height: 18
                            radius: 9
                            anchors.verticalCenter: parent.verticalCenter
                            color: "#1d4f60"
                            border.width: 1
                            border.color: "#7cc7e8"
                            Text {
                                anchors.centerIn: parent
                                text: "ON"
                                color: "#b4f0dc"
                                font.pixelSize: 9
                                font.weight: Font.DemiBold
                            }
                        }
                    }
                    onTriggered: {
                        if (typeof settingsBridge !== "undefined" && settingsBridge && typeof settingsBridge.setPersonaAndPersist === "function") {
                            const res = settingsBridge.setPersonaAndPersist(pmi.modelData.id)
                            if (res && res.persona)
                                win.localPersona = res.persona
                        }
                    }
                }
            }
            MenuSeparator {
                padding: 4
                contentItem: Rectangle {
                    implicitHeight: 1
                    color: "#223047"
                }
            }
            StyledMenuItem {
                text: "Personality & Style..."
                onTriggered: settingsWindow.openPersonality()
            }
        }

        MenuSeparator {
            padding: 4
            contentItem: Rectangle {
                implicitHeight: 1
                color: "#223047"
            }
        }

        Menu {
            id: controlModeSubMenu
            popupType: Popup.Window
            title: "Control Mode (" + presence.controlMode + ")"
            implicitWidth: 230
            padding: 6
            background: Rectangle {
                radius: 12
                color: "#111724"
                border.width: 1
                border.color: "#2a3952"
            }
            StyledMenuItem {
                text: "Background (AT-SPI)"
                badge: presence.controlMode === "background" ? "ON" : ""
                badgeActive: presence.controlMode === "background"
                onTriggered: contextMenu.switchControlMode("background")
            }
            StyledMenuItem {
                text: "Dry-run (Preview)"
                badge: presence.controlMode === "dry_run" ? "ON" : ""
                badgeActive: presence.controlMode === "dry_run"
                onTriggered: contextMenu.switchControlMode("dry_run")
            }
            StyledMenuItem {
                text: "Guide (Draw Only)"
                badge: presence.controlMode === "guide" ? "ON" : ""
                badgeActive: presence.controlMode === "guide"
                onTriggered: contextMenu.switchControlMode("guide")
            }
            StyledMenuItem {
                text: "Drive (Mouse / Keys)"
                badge: presence.controlMode === "drive" ? "ON" : ""
                badgeActive: presence.controlMode === "drive"
                onTriggered: contextMenu.switchControlMode("drive")
            }
        }

        StyledMenuItem {
            text: "Type a Command..."
            onTriggered: typeBar.openBar()
        }

        StyledMenuItem {
            text: "Stop / Emergency Stop"
            enabled: win.speaking || win.busy || presence.guideActive || presence.hasPendingApproval
            onTriggered: presence.stopSpeaking()
        }

        MenuSeparator {
            padding: 4
            contentItem: Rectangle {
                implicitHeight: 1
                color: "#223047"
            }
        }

        StyledMenuItem {
            text: "Self-Diagnose..."
            onTriggered: settingsWindow.openDiagnostics()
        }

        StyledMenuItem {
            text: "Settings..."
            onTriggered: settingsWindow.openSettings()
        }

        StyledMenuItem {
            text: "Reset Position"
            onTriggered: win.resetOrbPosition()
        }

        MenuSeparator {
            padding: 4
            contentItem: Rectangle {
                implicitHeight: 1
                color: "#223047"
            }
        }

        StyledMenuItem {
            text: "Reload Bubble"
            onTriggered: presence.reloadBubble()
        }

        StyledMenuItem {
            text: "Close Bubble"
            onTriggered: presence.closeBubble()
        }
    }

    // Compact focusable floating command bar (separate Window so the orb stays non-focus-stealing).
    Window {
        id: typeBar
        visible: false
        width: 360
        height: 48
        color: "transparent"
        flags: Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        title: "Ask Autum"

        function openBar() {
            const availW = Screen.desktopAvailableWidth > 0 ? Screen.desktopAvailableWidth : Screen.width
            const availH = Screen.desktopAvailableHeight > 0 ? Screen.desktopAvailableHeight : Screen.height
            typeBar.x = Math.max(Screen.virtualX + 16, Screen.virtualX + availW - typeBar.width - Math.max(24, win.margin))
            typeBar.y = Math.max(Screen.virtualY + 16, Screen.virtualY + availH - typeBar.height - win.size - 32)
            typeBar.show()
            typeBar.raise()
            typeBar.requestActivate()
            typeInput.forceActiveFocus()
            typeInput.selectAll()
        }

        function submitAndClose() {
            const txt = typeInput.text.trim()
            if (txt.length > 0 && presence && typeof presence.sendText === "function")
                presence.sendText(txt)
            typeInput.text = ""
            typeBar.hide()
        }

        Rectangle {
            anchors.fill: parent
            radius: 24
            color: "#ee0f1724"
            border.width: 1.5
            border.color: typeInput.activeFocus ? "#7cc7e8" : "#2a3952"

            Row {
                anchors.fill: parent
                anchors.leftMargin: 16
                anchors.rightMargin: 10
                spacing: 8

                TextInput {
                    id: typeInput
                    width: parent.width - sendBtn.width - 8
                    height: parent.height
                    verticalAlignment: Text.AlignVCenter
                    color: "#eef6fc"
                    selectionColor: "#2d5a7b"
                    selectedTextColor: "#ffffff"
                    font.pixelSize: 13
                    clip: true
                    Keys.onReturnPressed: typeBar.submitAndClose()
                    Keys.onEnterPressed: typeBar.submitAndClose()
                    Keys.onEscapePressed: {
                        typeInput.text = ""
                        typeBar.hide()
                    }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "Ask Autum or type a command…"
                        color: "#7f92ad"
                        font.pixelSize: 13
                        visible: typeInput.text.length === 0
                    }
                }

                Rectangle {
                    id: sendBtn
                    width: 30
                    height: 30
                    radius: 15
                    anchors.verticalCenter: parent.verticalCenter
                    color: sendMouse.containsMouse ? "#7cc7e8" : "#1f3047"
                    Text {
                        anchors.centerIn: parent
                        text: "↵"
                        color: sendMouse.containsMouse ? "#0b111b" : "#dce9f7"
                        font.pixelSize: 14
                        font.weight: Font.Bold
                    }
                    MouseArea {
                        id: sendMouse
                        anchors.fill: parent
                        hoverEnabled: true
                        cursorShape: Qt.PointingHandCursor
                        onClicked: typeBar.submitAndClose()
                    }
                }
            }
        }
    }

    SettingsWindow {
        id: settingsWindow
    }
}
