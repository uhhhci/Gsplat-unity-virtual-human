// SPDX-License-Identifier: MIT

using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

namespace Gsplat.Rig
{
    // Plays a SMPL-X pose sequence directly onto the SMPL-X skeleton by setting each joint's LOCAL
    // rotation from the clip's per-joint quaternions (produced by Tools/smplx_fit/export_anim.py,
    // which uses the SAME axis-angle->quaternion convention the skeleton was built with). This
    // BYPASSES Mecanim/Humanoid retargeting entirely, so it is correct by construction for this rig
    // — the natural animation path for a parametric SMPL-X avatar (AMASS motions or synthetic demos).
    //
    // Wiring: put this on (or next to) the skeleton instance; set SkeletonRoot to the same root the
    // GsplatSkinningBinding uses. Runs at execution order -50 so it poses bones BEFORE the binding's
    // LateUpdate skins them. Do NOT also drive the skeleton with an Animator (disable/remove it).
    [ExecuteAlways]
    [DefaultExecutionOrder(-50)]
    public class SmplxPoseDriver : MonoBehaviour
    {
        [Tooltip("The .smplxanim.json metadata TextAsset from export_anim.py.")]
        public TextAsset AnimMeta;

        [Tooltip("The .smplxanim.bytes binary TextAsset from export_anim.py.")]
        public TextAsset AnimData;

        [Tooltip("Root of the SMPL-X skeleton (the same one assigned to GsplatSkinningBinding.SkeletonRoot). " +
                 "Bones are matched to clip joints by name.")]
        public Transform SkeletonRoot;

        public bool Play = true;
        public bool Loop = true;
        [Range(0.05f, 4f)] public float Speed = 1f;

        [Tooltip("Playback position in seconds. Scrub this in the Inspector to preview frames in edit mode.")]
        public float Time;

        [Tooltip("Apply the clip's root translation to the pelvis (scaled). Off = animate in place.")]
        public bool ApplyRootTranslation = false;

        [Tooltip("Scale for root translation. Set to the SMPL-X fit's 'scale' (~1.1) so AMASS metres " +
                 "match the scan-scaled skeleton. Ignored if the clip has no translation.")]
        public float RootTranslationScale = 1f;

        [Header("Root orientation")]
        [Tooltip("Pre-rotation applied to the pelvis, on top of the clip's own global orientation.\n\n" +
                 "AMASS motions are captured in a Z-UP world, so their root_orient carries a ~90 deg " +
                 "X rotation that would lay this Y-up skeleton on its back. (-90, 0, 0) cancels it. " +
                 "Leave at zero for synthetic clips from `export_anim.py --demo`, whose root " +
                 "orientation is already identity.")]
        public Vector3 RootRotationOffsetEuler = Vector3.zero;

        [Tooltip("Also cancel the clip's initial heading, so frame 0 faces the same way the rest pose " +
                 "does. AMASS clips start at whatever yaw the performer happened to have in the capture " +
                 "volume; without this, a row of avatars all face different directions. Turning motion " +
                 "within the clip is preserved — only the constant frame-0 offset is removed.")]
        public bool NeutralizeInitialYaw = false;

        // Cached composition of RootRotationOffsetEuler and (optionally) the inverse frame-0 yaw.
        Quaternion m_rootPreRotation = Quaternion.identity;

        [Header("Face")]
        [Tooltip("Play the clip's facial expression track, if it has one (SXAN v2). Jaw and gaze " +
                 "are ordinary joints (22/23/24) and are always played — they need nothing here.\n\n" +
                 "Expression is NOT a joint: it is a per-vertex blendshape the skinning compute " +
                 "shader applies before LBS. It only shows up if the GsplatSkinningBinding's " +
                 "RigProxyAsset was baked from a SMPL-X rig package that carries the basis.")]
        public bool PlayExpression = true;

        [Range(0f, 3f)]
        [Tooltip("Scales the clip's expression coefficients. 1 = as authored. Expression is subtle " +
                 "(peak ~6 mm per unit coefficient), so this is here to exaggerate for inspection, " +
                 "not because the clip is wrong.")]
        public float ExpressionScale = 1f;

        // Current frame's interpolated expression coefficients, or null when the clip has no
        // expression track. Read by GsplatSkinningBinding each frame.
        public float[] ExpressionCoefficients => m_exprActive ? m_exprCurrent : null;
        public int ExpressionCount => m_exprCount;

        [Serializable]
        class Meta
        {
            public string format;
            public float fps;
            public int frameCount;
            public int jointCount;
            public bool hasTranslation;
            public int expressionCount;
            public string[] jointNames;
        }

        // Parsed clip.
        int m_frameCount, m_jointCount;
        float m_fps;
        bool m_hasTrans;
        Quaternion[] m_rot;     // [frame * jointCount + joint]
        Vector3[] m_trans;      // [frame]
        string[] m_jointNames;

        // Expression track (SXAN v2 only; zero/null for v1 clips).
        int m_exprCount;
        float[] m_expr;         // [frame * exprCount + component]
        float[] m_exprCurrent;  // [exprCount], interpolated for the current Time
        bool m_exprActive;

        // Binding to live transforms.
        Transform[] m_bones;    // [joint]
        Transform m_pelvis;
        Vector3 m_pelvisRestLocalPos;
        bool m_loaded;

        // Change tracking.
        TextAsset m_loadedMeta, m_loadedData;
        Transform m_lastRoot;
        double m_lastEditorTime;
        float m_lastAppliedTime = float.NaN;   // NaN so the first editor tick always poses

        void OnEnable()
        {
            LoadIfNeeded();
#if UNITY_EDITOR
            UnityEditor.EditorApplication.update += EditorTick;
            m_lastEditorTime = UnityEditor.EditorApplication.timeSinceStartup;
#endif
        }

        void OnDisable()
        {
#if UNITY_EDITOR
            UnityEditor.EditorApplication.update -= EditorTick;
#endif
        }

        void OnValidate() => m_loaded = false; // reload on inspector edits

        void LateUpdate()
        {
            if (!LoadIfNeeded()) return;
            if (Application.isPlaying && Play)
                Advance(UnityEngine.Time.deltaTime);
            ApplyPose();
        }

        /// <summary>Parse the clip if it is not already parsed. True once the bones are bound.</summary>
        public bool TryLoad() => LoadIfNeeded();

        /// <summary>Clip length in seconds, or 0 before <see cref="TryLoad"/> succeeds.</summary>
        public float DurationSeconds => m_fps > 0f && m_frameCount > 0 ? m_frameCount / m_fps : 0f;

        /// <summary>
        /// Seek to <paramref name="time"/> and pose the skeleton immediately, without waiting for
        /// a frame.
        /// </summary>
        /// <remarks>
        /// For editor tooling that needs the posed bone transforms synchronously — picking a
        /// static pose out of a clip means evaluating dozens of candidate frames and reading the
        /// resulting joint positions, and neither <c>LateUpdate</c> nor <c>EditorTick</c> will run
        /// in the middle of that. <c>EditorTick</c> in particular only poses while
        /// <see cref="Play"/> is on, which is exactly the case a static pose is not.
        /// </remarks>
        public bool Evaluate(float time)
        {
            Time = time;
            if (!LoadIfNeeded()) return false;
            ApplyPose();
            return true;
        }

#if UNITY_EDITOR
        void EditorTick()
        {
            double now = UnityEditor.EditorApplication.timeSinceStartup;
            float dt = (float)(now - m_lastEditorTime);
            m_lastEditorTime = now;
            if (Application.isPlaying) return;       // play mode handled in LateUpdate
            if (!isActiveAndEnabled) return;
            if (!m_loaded || m_frameCount < 1) return;

            if (Play && m_frameCount > 1) Advance(dt);
            // Re-pose while playing, and also whenever Time has been moved by hand. Without the
            // second case a paused driver ignores the Inspector's Time slider, which is the only
            // way to hand-pick a pose for a figure meant to stand still.
            else if (Mathf.Approximately(Time, m_lastAppliedTime)) return;

            m_lastAppliedTime = Time;
            ApplyPose();
            UnityEditor.SceneView.RepaintAll();
        }
#endif

        void Advance(float dt)
        {
            if (m_fps <= 0f || m_frameCount <= 0) return;
            float duration = m_frameCount / m_fps;
            Time += dt * Speed;
            if (Loop)
                Time = Mathf.Repeat(Time, duration);
            else
                Time = Mathf.Clamp(Time, 0f, duration);
        }

        bool LoadIfNeeded()
        {
            bool same = m_loaded && m_loadedMeta == AnimMeta && m_loadedData == AnimData;
            if (same)
            {
                if (SkeletonRoot != m_lastRoot) BuildBoneMap();
                return m_bones != null;
            }

            m_loaded = false;
            if (AnimMeta == null || AnimData == null || AnimData.bytes == null) return false;

            var meta = JsonUtility.FromJson<Meta>(AnimMeta.text);
            if (meta == null || meta.format != "smplxanim" || meta.jointNames == null)
            {
                Debug.LogError("[SmplxPoseDriver] AnimMeta is not a valid .smplxanim.json.", this);
                return false;
            }
            m_jointNames = meta.jointNames;

            if (!ParseData(AnimData.bytes)) return false;

            if (m_jointNames.Length != m_jointCount)
                Debug.LogWarning($"[SmplxPoseDriver] meta jointNames ({m_jointNames.Length}) != " +
                                 $"data jointCount ({m_jointCount}); using min.", this);

            m_loadedMeta = AnimMeta;
            m_loadedData = AnimData;
            m_loaded = true;
            UpdateRootPreRotation();
            BuildBoneMap();
            return m_bones != null;
        }

        // Composes RootRotationOffsetEuler with, optionally, the inverse of the clip's frame-0 heading.
        // Recomputed on load; OnValidate forces a reload, so inspector edits land here too.
        void UpdateRootPreRotation()
        {
            var offset = Quaternion.Euler(RootRotationOffsetEuler);
            m_rootPreRotation = offset;
            if (!NeutralizeInitialYaw || m_rot == null || m_rot.Length == 0) return;

            Quaternion frame0 = offset * m_rot[0];
            Vector3 fwd = frame0 * Vector3.forward;
            fwd.y = 0f;
            if (fwd.sqrMagnitude < 1e-8f)
            {
                // Pelvis points straight up or down at frame 0 (a clip opening mid-cartwheel, say),
                // so its forward axis carries no heading. The up axis is well-conditioned there.
                fwd = frame0 * Vector3.up;
                fwd.y = 0f;
                if (fwd.sqrMagnitude < 1e-8f) return;   // degenerate both ways; leave the offset alone
            }
            var heading = Quaternion.LookRotation(fwd.normalized, Vector3.up);
            m_rootPreRotation = Quaternion.Inverse(heading) * offset;
        }

        bool ParseData(byte[] bytes)
        {
            using var ms = new MemoryStream(bytes);
            using var r = new BinaryReader(ms);
            var magic = r.ReadBytes(4);
            if (magic.Length != 4 || magic[0] != (byte)'S' || magic[1] != (byte)'X' ||
                magic[2] != (byte)'A' || magic[3] != (byte)'N')
            {
                Debug.LogError("[SmplxPoseDriver] AnimData: bad magic (expected 'SXAN').", this);
                return false;
            }
            uint version = r.ReadUInt32();
            // v1 = joints (+ optional root translation). v2 appends a per-frame facial
            // expression track. Every clip exported before the face milestone is v1, and
            // export_anim.py still emits v1 whenever a motion carries no expression — so the
            // v1 branch here is the common case, not a legacy path.
            if (version != 1 && version != 2)
            {
                Debug.LogError($"[SmplxPoseDriver] AnimData: unsupported version {version}.", this);
                return false;
            }
            m_frameCount = r.ReadInt32();
            m_jointCount = r.ReadInt32();
            m_fps = r.ReadSingle();
            m_hasTrans = r.ReadInt32() != 0;
            m_exprCount = version >= 2 ? r.ReadInt32() : 0;

            int n = m_frameCount * m_jointCount;
            m_rot = new Quaternion[n];
            for (int i = 0; i < n; i++)
                m_rot[i] = new Quaternion(r.ReadSingle(), r.ReadSingle(), r.ReadSingle(), r.ReadSingle());

            if (m_hasTrans)
            {
                m_trans = new Vector3[m_frameCount];
                for (int f = 0; f < m_frameCount; f++)
                    m_trans[f] = new Vector3(r.ReadSingle(), r.ReadSingle(), r.ReadSingle());
            }
            else m_trans = null;

            if (m_exprCount > 0)
            {
                m_expr = new float[m_frameCount * m_exprCount];
                for (int i = 0; i < m_expr.Length; i++)
                    m_expr[i] = r.ReadSingle();
                m_exprCurrent = new float[m_exprCount];
            }
            else
            {
                m_expr = null;
                m_exprCurrent = null;
            }
            m_exprActive = false;
            return true;
        }

        void BuildBoneMap()
        {
            m_lastRoot = SkeletonRoot;
            m_bones = null;
            m_pelvis = null;
            if (SkeletonRoot == null || m_jointNames == null) return;

            var byName = new Dictionary<string, Transform>(StringComparer.Ordinal);
            Collect(SkeletonRoot, byName);

            int jc = Mathf.Min(m_jointCount, m_jointNames.Length);
            m_bones = new Transform[jc];
            int missing = 0;
            for (int j = 0; j < jc; j++)
            {
                if (!string.IsNullOrEmpty(m_jointNames[j]) && byName.TryGetValue(m_jointNames[j], out var t))
                    m_bones[j] = t;
                else missing++;
            }
            // Pelvis (joint 0) carries root translation.
            if (m_bones.Length > 0 && m_bones[0] != null)
            {
                m_pelvis = m_bones[0];
                m_pelvisRestLocalPos = m_pelvis.localPosition;
            }
            if (missing > 0)
                Debug.LogWarning($"[SmplxPoseDriver] {missing}/{jc} clip joints not found under " +
                                 $"'{SkeletonRoot.name}'. Those bones won't be driven.", this);
        }

        static void Collect(Transform root, Dictionary<string, Transform> dict)
        {
            if (root == null) return;
            if (!dict.ContainsKey(root.name)) dict[root.name] = root;
            for (int i = 0; i < root.childCount; i++)
                Collect(root.GetChild(i), dict);
        }

        void ApplyPose()
        {
            if (!m_loaded || m_bones == null || m_frameCount <= 0) return;

            float frameF = (m_fps > 0f ? Time * m_fps : 0f);
            int f0 = Mathf.Clamp(Mathf.FloorToInt(frameF), 0, m_frameCount - 1);
            int f1 = Loop ? (f0 + 1) % m_frameCount : Mathf.Min(f0 + 1, m_frameCount - 1);
            float frac = frameF - Mathf.Floor(frameF);

            int baseRow0 = f0 * m_jointCount;
            int baseRow1 = f1 * m_jointCount;
            for (int j = 0; j < m_bones.Length; j++)
            {
                var b = m_bones[j];
                if (b == null) continue;
                Quaternion q = Quaternion.Slerp(m_rot[baseRow0 + j], m_rot[baseRow1 + j], frac);
                // Joint 0 is the pelvis — the clip's global orientation. Everything below it is a
                // local joint rotation and must be left untouched.
                if (j == 0) q = m_rootPreRotation * q;
                b.localRotation = q;
            }

            if (ApplyRootTranslation && m_hasTrans && m_pelvis != null)
            {
                Vector3 tr = Vector3.Lerp(m_trans[f0], m_trans[f1], frac) * RootTranslationScale;
                m_pelvis.localPosition = m_pelvisRestLocalPos + tr;
            }

            // Expression coefficients for this frame. Linear interpolation is right here where
            // slerp was right for the rotations: these are coordinates in a linear blendshape
            // basis, so interpolating them equals interpolating the resulting vertex positions.
            m_exprActive = PlayExpression && m_exprCount > 0 && m_expr != null;
            if (m_exprActive)
            {
                int e0 = f0 * m_exprCount, e1 = f1 * m_exprCount;
                for (int k = 0; k < m_exprCount; k++)
                    m_exprCurrent[k] = Mathf.Lerp(m_expr[e0 + k], m_expr[e1 + k], frac) * ExpressionScale;
            }
        }
    }
}
