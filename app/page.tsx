"use client";

import { useEffect, useState } from "react";
import WebcamFeed from "./components/WebcamFeed";
import StatusDisplay from "./components/StatusDisplay";
import "./globals.css";
import { checkPosture } from "./lib/api";

export default function Page() {
  useEffect(() => {
    const onUnhandledRejection = (e: PromiseRejectionEvent) => console.error("Unhandled:", e.reason);
    const onError = (e: ErrorEvent) => console.error("Window error:", e.message, e.error);
    window.addEventListener("unhandledrejection", onUnhandledRejection);
    window.addEventListener("error", onError);
    return () => {
      window.removeEventListener("unhandledrejection", onUnhandledRejection);
      window.removeEventListener("error", onError);
    };
  }, []);

  const [status, setStatus] = useState<string>("unknown");
  const [message, setMessage] = useState<string>("");

  const handleCapture = async (image: string) => {
    try {
      const data = await checkPosture(image);
      setStatus(data.status);
      setMessage(data.message);
    } catch {
      setStatus("unknown");
      setMessage("Failed to contact posture service.");
    }
  };

  return (
    <main className="pp-root">
      <div className="pp-card">
        <h1 className="pp-title">Posture Pal</h1>
        <StatusDisplay status={status} message={message} persistSeconds={0} />
        <WebcamFeed onCapture={handleCapture} />
      </div>
    </main>
  );
}
