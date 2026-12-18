// Wayland layer-shell wrapper for the clickable ApprovalPill (bottom-center).
import QtQuick
import org.kde.layershell as LayerShell

ApprovalPill {
    flags: Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus
    LayerShell.Window.anchors: LayerShell.Window.AnchorBottom
    LayerShell.Window.layer: LayerShell.Window.LayerOverlay
    LayerShell.Window.exclusionZone: 0
    LayerShell.Window.keyboardInteractivity: LayerShell.Window.KeyboardInteractivityNone
    LayerShell.Window.activateOnShow: false
    LayerShell.Window.wantsToBeOnActiveScreen: true
    LayerShell.Window.scope: "autum-approval"
    LayerShell.Window.margins.bottom: 48
}
