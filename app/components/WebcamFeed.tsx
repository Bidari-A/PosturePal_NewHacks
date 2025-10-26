"use client";
import { useEffect, useRef } from "react";

type Props = { onCapture: (dataUrl: string) => void };

// throttle to ~5 fps
const TARGET_FPS = 5;
const MIN_INTERVAL_MS = 1000 / TARGET_FPS;

export default function WebcamFeed({ onCapture }: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const lastSentRef = useRef<number>(0);
  const onCaptureRef = useRef(onCapture);           // <- hold latest callback
  onCaptureRef.current = onCapture;                 // update ref each render

  useEffect(() => {
    let stream: MediaStream | null = null;
    let raf = 0;

    async function start() {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      tick();
    }

    function tick() {
      raf = requestAnimationFrame(tick);
      const v = videoRef.current, c = canvasRef.current;
      if (!v || !c) return;

      const now = performance.now();
      if (now - lastSentRef.current < MIN_INTERVAL_MS) return;
      lastSentRef.current = now;

      const w = v.videoWidth || 640;
      const h = v.videoHeight || 480;
      c.width = w; c.height = h;

      const ctx = c.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(v, 0, 0, w, h);

      try {
        const dataUrl = c.toDataURL("image/jpeg", 0.85);
        onCaptureRef.current?.(dataUrl);            // <- use ref, no re-mount
      } catch {}
    }

    start().catch(console.error);
    return () => {
      cancelAnimationFrame(raf);
      if (stream) stream.getTracks().forEach(t => t.stop());
    };
  }, []); // <- start ONCE

  return (
    <div className="pp-video-wrap">
      <video ref={videoRef} className="pp-video" playsInline muted />
      <canvas ref={canvasRef} className="pp-hidden-canvas" />
    </div>
  );
}
