// Compact clickable confirmation pill shown when Autum requests approval
// for a risky or Drive action (separate from click-through GuideOverlay).
import QtQuick
import QtQuick.Window
import QtQuick.Layouts

Window {
    id: pillWin
    visible: presence.hasPendingApproval
    color: "transparent"
    flags: Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool | Qt.WindowDoesNotAcceptFocus
    width: Math.min(520, Math.max(320, row.implicitWidth + 32))
    height: 60
    x: Screen.virtualX + (Screen.width - width) / 2
    y: Screen.virtualY + Screen.height - height - 48
    title: "Autum Confirmation"

    Rectangle {
        anchors.fill: parent
        radius: 14
        color: Qt.rgba(0.06, 0.09, 0.14, 0.94)
        border.color: "#f5c542"
        border.width: 1.5

        RowLayout {
            id: row
            anchors.fill: parent
            anchors.leftMargin: 16
            anchors.rightMargin: 12
            spacing: 12

            Text {
                Layout.fillWidth: true
                text: "Confirm: " + ((presence.pendingApproval && presence.pendingApproval.target) || "action")
                color: "#eef6fc"
                font.pixelSize: 13
                font.weight: Font.Medium
                elide: Text.ElideRight
            }

            Rectangle {
                width: 72
                height: 34
                radius: 8
                color: cancelArea.containsMouse ? "#2d3b52" : "#1c2638"
                border.color: "#3c4f6e"
                border.width: 1
                Text { anchors.centerIn: parent; text: "Cancel"; color: "#d5e0ee"; font.pixelSize: 12; font.weight: Font.DemiBold }
                MouseArea {
                    id: cancelArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: presence.denyAction()
                }
            }

            Rectangle {
                width: 84
                height: 34
                radius: 8
                color: allowArea.containsMouse ? "#29748d" : "#1f5a6e"
                border.color: "#7cc7e8"
                border.width: 1
                Text { anchors.centerIn: parent; text: "Allow Now"; color: "#eef6fc"; font.pixelSize: 12; font.weight: Font.DemiBold }
                MouseArea {
                    id: allowArea
                    anchors.fill: parent
                    hoverEnabled: true
                    cursorShape: Qt.PointingHandCursor
                    onClicked: presence.approveAction()
                }
            }
        }
    }
}
