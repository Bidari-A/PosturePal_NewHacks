"use client";
import { useEffect, useRef, useState } from "react";

const API = process.env.NEXT_PUBLIC_POSTURE_API || "http://127.0.0.1:8000";

export default function PostureClient() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState("NO_DATA");
  const [message, setMessage] = useState("Waiting for data");

  // Ask for webcam
  useEffect(() => {
    (async () => {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
    })().catch(console.error);
  }, []);

  // Send a frame every 250 ms
  useEffect(() => {
    let t: any;
    const send = async () => {
      try {
        const v = videoRef.current, c = canvasRef.current;
        if (!v || !c) return;
        const W = 320, H = 240;
        c.width = W; c.height = H;
        const ctx = c.getContext("2d");
        if (!ctx) return;
        ctx.drawImage(v, 0, 0, W, H);
        const blob: Blob = await new Promise(res => c.toBlob(b => res(b as Blob), "image/jpeg", 0.7));
        const form = new FormData();
        form.append("frame", blob, "frame.jpg");
        await fetch(`${API}/ingest_frame`, { method: "POST", body: form, keepalive: true });
      } catch (e) {
        console.error("ingest_frame error", e);
      } finally {
        t = setTimeout(send, 250);
      }
    };
    send();
    return () => clearTimeout(t);
  }, []);

  // Poll /latest every 400 ms
  useEffect(() => {
    let t: any;
    const poll = async () => {
      try {
        const r = await fetch(`${API}/latest`, { cache: "no-store" });
        const j = await r.json();
        setStatus(j.status);
        setMessage(j.message);
      } catch {}
      t = setTimeout(poll, 400);
    };
    poll();
    return () => clearTimeout(t);
  }, []);

  return (
    <div style={{ padding: 16, display: "grid", gap: 8 }}>
      <div>Status: <b>{status}</b></div>
      <div>Message: {message}</div>
      <video ref={videoRef} muted playsInline style={{ width: 320, border: "1px solid #ccc", borderRadius: 8 }} />
      <canvas ref={canvasRef} style={{ display: "none" }} />
    </div>
  );
}
