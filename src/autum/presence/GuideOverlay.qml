// Click-through full-screen Guide overlay (X11 fallback & base component).
// Renders circles, highlight boxes, arrows, and callout labels emitted via
// `guide.annotation` events. Never accepts focus and never intercepts clicks.
import QtQuick
import QtQuick.Window

Window {
    id: guideWin
    visible: presence.guideActive
    color: "transparent"
    flags: Qt.FramelessWindowHint
         | Qt.WindowStaysOnTopHint
         | Qt.Tool
         | Qt.WindowDoesNotAcceptFocus
         | Qt.WindowTransparentForInput
    x: Screen.virtualX
    y: Screen.virtualY
    width: Screen.width
    height: Screen.height
    title: "Autum Guide Overlay"

    Canvas {
        id: canvas
        anchors.fill: parent
        antialiasing: true

        Connections {
            target: presence
            function onGuideChanged() { canvas.requestPaint() }
        }
        onVisibleChanged: if (visible) requestPaint()

        onPaint: {
            var ctx = getContext("2d")
            ctx.clearRect(0, 0, width, height)
            var items = presence.guideItems || []
            for (var i = 0; i < items.length; i++) {
                var it = items[i]
                var kind = (it.kind || "highlight").toString()
                var accent = (it.color || "#7cc7e8").toString()
                var x = Number(it.x || 0)
                var y = Number(it.y || 0)
                var w = Number(it.w || 0)
                var h = Number(it.h || 0)
                var r = Number(it.r || 36)

                ctx.save()
                ctx.strokeStyle = accent
                ctx.lineWidth = 3.0
                ctx.shadowColor = accent
                ctx.shadowBlur = 12

                if (kind === "circle" || kind === "point") {
                    ctx.beginPath()
                    ctx.arc(x, y, Math.max(12, r), 0, Math.PI * 2)
                    ctx.stroke()
                    ctx.fillStyle = "rgba(124, 199, 232, 0.14)"
                    ctx.fill()
                    if (kind === "point") {
                        ctx.beginPath()
                        ctx.arc(x, y, 5, 0, Math.PI * 2)
                        ctx.fillStyle = accent
                        ctx.fill()
                    }
                } else if (kind === "highlight") {
                    var bw = Math.max(24, w)
                    var bh = Math.max(24, h)
                    ctx.fillStyle = "rgba(124, 199, 232, 0.14)"
                    ctx.fillRect(x, y, bw, bh)
                    ctx.strokeRect(x, y, bw, bh)
                } else if (kind === "arrow") {
                    var x2 = (it.x2 !== undefined && it.x2 !== null) ? Number(it.x2) : (x + 80)
                    var y2 = (it.y2 !== undefined && it.y2 !== null) ? Number(it.y2) : y
                    ctx.beginPath()
                    ctx.moveTo(x, y)
                    ctx.lineTo(x2, y2)
                    ctx.stroke()
                    var ang = Math.atan2(y2 - y, x2 - x)
                    var head = 14
                    ctx.beginPath()
                    ctx.moveTo(x2, y2)
                    ctx.lineTo(x2 - head * Math.cos(ang - 0.45), y2 - head * Math.sin(ang - 0.45))
                    ctx.lineTo(x2 - head * Math.cos(ang + 0.45), y2 - head * Math.sin(ang + 0.45))
                    ctx.closePath()
                    ctx.fillStyle = accent
                    ctx.fill()
                }
                ctx.restore()
            }
        }
    }

    // Smoothly spring-animated target reticle for ScreenAgent dry-run / background / drive actions
    Item {
        id: cursorReticle
        visible: presence.cursorActive
        width: 44
        height: 44
        property color accent: (presence.cursorItem.color || "#7cc7e8").toString()
        x: Math.max(0, Math.min(guideWin.width - width, Number(presence.cursorItem.x || 0) - width / 2))
        y: Math.max(0, Math.min(guideWin.height - height, Number(presence.cursorItem.y || 0) - height / 2))
        Behavior on x { NumberAnimation { duration: 200; easing.type: Easing.OutCubic } }
        Behavior on y { NumberAnimation { duration: 200; easing.type: Easing.OutCubic } }

        Rectangle {
            id: pulseRing
            anchors.centerIn: parent
            width: 38
            height: 38
            radius: 19
            color: Qt.rgba(cursorReticle.accent.r, cursorReticle.accent.g, cursorReticle.accent.b, 0.14)
            border.color: cursorReticle.accent
            border.width: 2.5
            SequentialAnimation on scale {
                running: cursorReticle.visible
                loops: Animation.Infinite
                NumberAnimation { from: 0.92; to: 1.16; duration: 550; easing.type: Easing.InOutSine }
                NumberAnimation { from: 1.16; to: 0.92; duration: 550; easing.type: Easing.InOutSine }
            }
        }
        Rectangle {
            anchors.centerIn: parent
            width: 8
            height: 8
            radius: 4
            color: cursorReticle.accent
        }

        Rectangle {
            property string cLabel: (presence.cursorItem.label || "").toString()
            visible: cLabel.length > 0
            anchors.horizontalCenter: parent.horizontalCenter
            anchors.bottom: parent.top
            anchors.bottomMargin: 8
            width: cLbl.implicitWidth + 16
            height: cLbl.implicitHeight + 8
            radius: 8
            color: Qt.rgba(0.06, 0.08, 0.12, 0.90)
            border.color: cursorReticle.accent
            border.width: 1.5
            Text {
                id: cLbl
                anchors.centerIn: parent
                text: parent.cLabel
                color: "#eef6fc"
                font.pixelSize: 12
                font.weight: Font.Medium
            }
        }
    }

    Repeater {
        model: presence.guideItems
        delegate: Rectangle {
            required property var modelData
            property string labelText: (modelData.label || "").toString()
            property bool isBadge: (modelData.kind || "").toString() === "badge"
            visible: labelText.length > 0 && (modelData.kind || "").toString() !== "cursor"
            width: isBadge ? Math.max(26, lbl.implicitWidth + 12) : (lbl.implicitWidth + 18)
            height: isBadge ? 26 : (lbl.implicitHeight + 10)
            x: isBadge
               ? Math.max(2, Math.min(guideWin.width - width - 2, Number(modelData.x || 0) - width / 2))
               : Math.max(12, Math.min(guideWin.width - width - 12, Number(modelData.x || 0)))
            y: isBadge
               ? Math.max(2, Math.min(guideWin.height - height - 2, Number(modelData.y || 0) - height / 2))
               : Math.max(12, Math.min(guideWin.height - height - 12, Number(modelData.y || 0) - height - 10))
            radius: isBadge ? 13 : 8
            color: isBadge ? Qt.rgba(0.05, 0.09, 0.16, 0.94) : Qt.rgba(0.06, 0.08, 0.12, 0.90)
            border.color: (modelData.color || "#7cc7e8").toString()
            border.width: isBadge ? 2.0 : 1.5

            Text {
                id: lbl
                anchors.centerIn: parent
                text: parent.labelText
                color: "#eef6fc"
                font.pixelSize: parent.isBadge ? 12 : 13
                font.weight: parent.isBadge ? Font.Bold : Font.Medium
            }
        }
    }
}
