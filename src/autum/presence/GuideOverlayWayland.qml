// Wayland click-through Guide overlay using org.kde.layershell (LayerOverlay).
// Anchored to all 4 edges with zero keyboard interactivity and Qt.WindowTransparentForInput
// so every mouse click passes directly through to windows underneath.
import QtQuick
import org.kde.layershell as LayerShell

GuideOverlay {
    flags: Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus | Qt.WindowTransparentForInput
    LayerShell.Window.anchors: LayerShell.Window.AnchorTop
                             | LayerShell.Window.AnchorBottom
                             | LayerShell.Window.AnchorLeft
                             | LayerShell.Window.AnchorRight
    LayerShell.Window.layer: LayerShell.Window.LayerOverlay
    LayerShell.Window.exclusionZone: -1
    LayerShell.Window.keyboardInteractivity: LayerShell.Window.KeyboardInteractivityNone
    LayerShell.Window.activateOnShow: false
    LayerShell.Window.wantsToBeOnActiveScreen: true
    LayerShell.Window.scope: "autum-guide"
}
