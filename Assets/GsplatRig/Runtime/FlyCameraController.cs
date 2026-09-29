// SPDX-License-Identifier: MIT

using UnityEngine;
#if ENABLE_INPUT_SYSTEM
using UnityEngine.InputSystem;
#endif

namespace Gsplat.Rig
{
    // Scene-view-style flythrough camera for the demo scenes. Not part of the rig pipeline — it just
    // makes LhmSmplxShowcase.unity navigable at Play time.
    //
    // Bindings deliberately mirror Unity's own Scene view flythrough, so it needs no learning:
    //   right-drag        look around
    //   W A S D           move on the view plane        (arrow keys also work)
    //   Q / E             down / up along world Y
    //   Shift             fast, Ctrl slow
    //   scroll wheel      change the base speed
    //   R                 back to the starting viewpoint
    //   F1                toggle the on-screen legend
    //
    // The project ships with activeInputHandler = "Input System Package (New)", under which the old
    // UnityEngine.Input class throws on first read. This reads through UnityEngine.InputSystem and
    // keeps a legacy branch only so the component survives someone flipping that setting.
    [AddComponentMenu("GsplatRig/Fly Camera Controller")]
    [RequireComponent(typeof(Camera))]
    public class FlyCameraController : MonoBehaviour
    {
        [Header("Movement")]
        [Tooltip("Metres per second at neutral speed. Scroll wheel scales this at runtime.")]
        public float MoveSpeed = 3f;

        [Tooltip("Multiplier while Shift is held.")]
        public float FastMultiplier = 4f;

        [Tooltip("Multiplier while Ctrl is held.")]
        public float SlowMultiplier = 0.25f;

        [Tooltip("Seconds for movement to reach the target velocity. 0 = instant, snappier but jerkier.")]
        [Range(0f, 0.5f)] public float Damping = 0.08f;

        [Header("Look")]
        [Tooltip("Degrees of rotation per pixel of mouse movement while right-dragging.")]
        public float LookSensitivity = 0.12f;

        [Tooltip("Invert vertical look.")]
        public bool InvertY;

        [Tooltip("Hide and lock the cursor while right-dragging, so a fast drag cannot leave the " +
                 "Game view and silently drop the rotation.")]
        public bool LockCursorWhileLooking = true;

        [Header("UI")]
        [Tooltip("Draw the key legend in the corner of the Game view. F1 toggles at runtime.")]
        public bool ShowHelp = true;

        const float k_minSpeed = 0.2f;
        const float k_maxSpeed = 60f;
        const float k_maxPitch = 89f;

        Vector3 m_startPosition;
        Quaternion m_startRotation;
        float m_startSpeed;

        float m_yaw;
        float m_pitch;
        Vector3 m_velocity;
        bool m_looking;

        void Awake()
        {
            m_startPosition = transform.position;
            m_startRotation = transform.rotation;
            m_startSpeed = MoveSpeed;
            SyncAnglesFromTransform();
        }

        void OnEnable() => SyncAnglesFromTransform();

        void OnDisable() => SetLooking(false);

        // Euler angles are read back from the transform rather than kept as the sole source of truth,
        // so dropping this on a camera that was aimed in the editor picks up that aim instead of
        // snapping to identity.
        void SyncAnglesFromTransform()
        {
            Vector3 e = transform.rotation.eulerAngles;
            m_yaw = e.y;
            m_pitch = e.x > 180f ? e.x - 360f : e.x;   // eulerAngles is 0..360; we want -180..180
        }

        void Update()
        {
            if (ReadHelpTogglePressed()) ShowHelp = !ShowHelp;
            if (ReadResetPressed()) ResetView();

            SetLooking(ReadLookHeld());
            if (m_looking)
            {
                Vector2 delta = ReadLookDelta();
                m_yaw += delta.x * LookSensitivity;
                m_pitch += (InvertY ? delta.y : -delta.y) * LookSensitivity;
                m_pitch = Mathf.Clamp(m_pitch, -k_maxPitch, k_maxPitch);
                transform.rotation = Quaternion.Euler(m_pitch, m_yaw, 0f);
            }

            float scroll = ReadScroll();
            if (Mathf.Abs(scroll) > 0.01f)
            {
                // Geometric so one notch feels the same at 0.5 m/s and at 30 m/s.
                MoveSpeed = Mathf.Clamp(MoveSpeed * Mathf.Pow(1.15f, Mathf.Sign(scroll)),
                                        k_minSpeed, k_maxSpeed);
            }

            float speed = MoveSpeed;
            if (ReadFastHeld()) speed *= FastMultiplier;
            if (ReadSlowHeld()) speed *= SlowMultiplier;

            Vector3 input = ReadMoveInput();
            // Horizontal movement follows the view; vertical stays on world Y so Q/E always means
            // "straight down / straight up" regardless of pitch.
            Vector3 target = (transform.right * input.x + transform.forward * input.z) * speed
                             + Vector3.up * input.y * speed;

            m_velocity = Damping > 0f
                ? Vector3.Lerp(m_velocity, target, 1f - Mathf.Exp(-Time.unscaledDeltaTime / Damping))
                : target;

            transform.position += m_velocity * Time.unscaledDeltaTime;
        }

        public void ResetView()
        {
            transform.SetPositionAndRotation(m_startPosition, m_startRotation);
            MoveSpeed = m_startSpeed;
            m_velocity = Vector3.zero;
            SyncAnglesFromTransform();
        }

        void SetLooking(bool value)
        {
            if (value == m_looking) return;
            m_looking = value;
            if (!LockCursorWhileLooking) return;
            Cursor.lockState = value ? CursorLockMode.Locked : CursorLockMode.None;
            Cursor.visible = !value;
        }

        void OnGUI()
        {
            if (!ShowHelp) return;
            const float w = 250f, h = 132f;
            var rect = new Rect(10f, Screen.height - h - 10f, w, h);
            GUI.Box(rect, GUIContent.none);
            GUILayout.BeginArea(new Rect(rect.x + 10f, rect.y + 8f, w - 20f, h - 16f));
            GUILayout.Label("<b>Camera</b>  —  F1 hides this", RichLabel);
            GUILayout.Label("Right-drag   look", RichLabel);
            GUILayout.Label("W A S D      move    Q / E   down / up", RichLabel);
            GUILayout.Label("Shift fast   Ctrl slow", RichLabel);
            GUILayout.Label($"Scroll       speed ({MoveSpeed:0.0} m/s)", RichLabel);
            GUILayout.Label("R            reset view", RichLabel);
            GUILayout.EndArea();
        }

        // Per-instance, not static: a cached GUIStyle outlives a static field only until the next
        // domain reload, and with "Enter Play Mode Options" reloads disabled it would survive with a
        // stale font reference.
        GUIStyle m_richLabel;
        GUIStyle RichLabel => m_richLabel ??= new GUIStyle(GUI.skin.label) { richText = true };

        // ---------------------------------------------------------------- input backend

#if ENABLE_INPUT_SYSTEM
        Vector3 ReadMoveInput()
        {
            var k = Keyboard.current;
            if (k == null) return Vector3.zero;
            var v = Vector3.zero;
            if (k.wKey.isPressed || k.upArrowKey.isPressed) v.z += 1f;
            if (k.sKey.isPressed || k.downArrowKey.isPressed) v.z -= 1f;
            if (k.dKey.isPressed || k.rightArrowKey.isPressed) v.x += 1f;
            if (k.aKey.isPressed || k.leftArrowKey.isPressed) v.x -= 1f;
            if (k.eKey.isPressed) v.y += 1f;
            if (k.qKey.isPressed) v.y -= 1f;
            // Normalising keeps diagonals from being ~1.4x faster than a cardinal direction.
            return v.sqrMagnitude > 1f ? v.normalized : v;
        }

        static bool ReadLookHeld() => Mouse.current != null && Mouse.current.rightButton.isPressed;
        static Vector2 ReadLookDelta() => Mouse.current != null ? Mouse.current.delta.ReadValue() : Vector2.zero;
        static float ReadScroll() => Mouse.current != null ? Mouse.current.scroll.ReadValue().y : 0f;

        static bool ReadFastHeld() =>
            Keyboard.current != null && Keyboard.current.shiftKey.isPressed;

        static bool ReadSlowHeld() =>
            Keyboard.current != null && Keyboard.current.ctrlKey.isPressed;

        static bool ReadResetPressed() =>
            Keyboard.current != null && Keyboard.current.rKey.wasPressedThisFrame;

        static bool ReadHelpTogglePressed() =>
            Keyboard.current != null && Keyboard.current.f1Key.wasPressedThisFrame;

#elif ENABLE_LEGACY_INPUT_MANAGER
        // Only compiled if the project is switched back to the old input handling. Uses raw key
        // checks rather than named axes so it does not depend on the InputManager asset's contents.
        Vector3 ReadMoveInput()
        {
            var v = Vector3.zero;
            if (Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow)) v.z += 1f;
            if (Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow)) v.z -= 1f;
            if (Input.GetKey(KeyCode.D) || Input.GetKey(KeyCode.RightArrow)) v.x += 1f;
            if (Input.GetKey(KeyCode.A) || Input.GetKey(KeyCode.LeftArrow)) v.x -= 1f;
            if (Input.GetKey(KeyCode.E)) v.y += 1f;
            if (Input.GetKey(KeyCode.Q)) v.y -= 1f;
            return v.sqrMagnitude > 1f ? v.normalized : v;
        }

        static bool ReadLookHeld() => Input.GetMouseButton(1);

        // Legacy mouse axes are already frame-scaled, but they are tuned to a ~0.1 deg/pixel feel
        // rather than raw pixels; the factor brings them into the same range as the new backend so
        // LookSensitivity means the same thing either way.
        static Vector2 ReadLookDelta() =>
            new Vector2(Input.GetAxisRaw("Mouse X"), Input.GetAxisRaw("Mouse Y")) * 10f;

        static float ReadScroll() => Input.GetAxisRaw("Mouse ScrollWheel") * 100f;
        static bool ReadFastHeld() => Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift);
        static bool ReadSlowHeld() => Input.GetKey(KeyCode.LeftControl) || Input.GetKey(KeyCode.RightControl);
        static bool ReadResetPressed() => Input.GetKeyDown(KeyCode.R);
        static bool ReadHelpTogglePressed() => Input.GetKeyDown(KeyCode.F1);

#else
        Vector3 ReadMoveInput() => Vector3.zero;
        static bool ReadLookHeld() => false;
        static Vector2 ReadLookDelta() => Vector2.zero;
        static float ReadScroll() => 0f;
        static bool ReadFastHeld() => false;
        static bool ReadSlowHeld() => false;
        static bool ReadResetPressed() => false;
        static bool ReadHelpTogglePressed() => false;
#endif
    }
}
