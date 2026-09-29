// Draws every active GsplatRenderer in ONE call, from the world-space buffers produced by
// GsplatGather.compute and ordered by one global radix sort. That single draw is what makes
// Gaussians from different objects occlude each other correctly — see GsplatCompositor.cs.
//
// Everything that varies per object (model matrix, SH, effects, gamma) has already been resolved by
// the gather pass, so this shader only projects a world-space Gaussian and blends it.
//
// Copyright (c) 2026 Ke Li
// SPDX-License-Identifier: MIT

Shader "Gsplat/Composite"
{
    Properties {}
    SubShader
    {
        Tags
        {
            "RenderType"="Transparent"
            "Queue"="Transparent"
        }

        Pass
        {
            ZWrite Off
            Blend One OneMinusSrcAlpha
            Cull Off

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            // Colour is fully shaded by the gather pass, so the SH paths in Gsplat.hlsl are unused.
            // Declaring SH_BANDS_0 compiles them out (a zero-length sh[] array would not compile).
            #define SH_BANDS_0 1

            #include "UnityCG.cginc"
            #include "Gsplat.hlsl"

            int _SplatCount;
            int _SplatInstanceSize;

            StructuredBuffer<uint> _GOrderBuffer;
            StructuredBuffer<float3> _GPositionBuffer;
            StructuredBuffer<float3> _GCovABuffer;
            StructuredBuffer<float3> _GCovBBuffer;
            StructuredBuffer<float4> _GColorBuffer;

            struct appdata
            {
                float4 vertex : POSITION;
                #if !defined(UNITY_INSTANCING_ENABLED) && !defined(UNITY_PROCEDURAL_INSTANCING_ENABLED) && !defined(UNITY_STEREO_INSTANCING_ENABLED)
                uint instanceID : SV_InstanceID;
                #endif
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct v2f
            {
                float2 uv : TEXCOORD0;
                float4 vertex : SV_POSITION;
                float4 color: COLOR;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            bool InitSource(appdata v, out SplatSource source)
            {
                #if !defined(UNITY_INSTANCING_ENABLED) && !defined(UNITY_PROCEDURAL_INSTANCING_ENABLED) && !defined(UNITY_STEREO_INSTANCING_ENABLED)
                source.order = v.instanceID * _SplatInstanceSize + asuint(v.vertex.z);
                #else
                source.order = unity_InstanceID * _SplatInstanceSize + asuint(v.vertex.z);
                #endif

                if (source.order >= _SplatCount)
                    return false;

                source.id = _GOrderBuffer[source.order];
                source.cornerUV = float2(v.vertex.x, v.vertex.y);
                return true;
            }

            // Positions are already in world space, so the model matrix is identity and modelView
            // collapses to the view matrix. InitCorner consumes center.modelView as its W.
            bool InitCenterWS(float3 worldCenter, out SplatCenter center)
            {
                float4x4 modelView = UNITY_MATRIX_V;
                float4 centerView = mul(modelView, float4(worldCenter, 1.0));
                if (centerView.z > 0.0)
                {
                    return false;
                }
                float4 centerProj = mul(UNITY_MATRIX_P, centerView);
                centerProj.z = clamp(centerProj.z, -abs(centerProj.w), abs(centerProj.w));
                center.view = centerView.xyz / centerView.w;
                center.proj = centerProj;
                center.projMat00 = UNITY_MATRIX_P[0][0];
                center.modelView = modelView;
                return true;
            }

            v2f vert(appdata v)
            {
                v2f o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_OUTPUT(v2f, o);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

                SplatSource source;
                if (!InitSource(v, source))
                {
                    o.vertex = discardVec;
                    return o;
                }

                SplatCenter center;
                if (!InitCenterWS(_GPositionBuffer[source.id], center))
                {
                    o.vertex = discardVec;
                    return o;
                }

                SplatCovariance cov;
                cov.covA = _GCovABuffer[source.id];
                cov.covB = _GCovBBuffer[source.id];

                SplatCorner corner;
                if (!InitCorner(source, cov, center, corner))
                {
                    o.vertex = discardVec;
                    return o;
                }

                float4 color = _GColorBuffer[source.id];
                ClipCorner(corner, color.w);

                o.vertex = center.proj + float4(corner.offset.x, _ProjectionParams.x * corner.offset.y, 0, 0);
                o.color = color;
                o.uv = corner.uv;
                return o;
            }

            float4 frag(v2f i) : SV_Target
            {
                float A = dot(i.uv, i.uv);
                if (A > 1.0) discard;
                float alpha = exp(-A * 4.0) * i.color.a;
                if (alpha < 1.0 / 255.0) discard;
                // Gamma->linear was already applied per object by the gather pass.
                return float4(i.color.rgb * alpha, alpha);
            }
            ENDHLSL
        }
    }
}
