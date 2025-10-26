"use client";
import { useEffect, useRef, useState } from "react";

type Props = {
  status: string;
  message: string;
  persistSeconds: number;
};

const BAD_STATES = new Set(["POOR", "SIDE_TILT"]);

export default function StatusDisplay({ status, message }: Props) {
  // toast
  const [toast, setToast] = useState("");
  const [open, setOpen] = useState(false);

  // episode tracking across polls
  const lastStatusRef = useRef<string>("unknown");
  const episodeStartRef = useRef<number | null>(null);
  const lastRemindRef = useRef<number | null>(null);

  useEffect(() => {
    const now = Date.now();
    const lastStatus = lastStatusRef.current;

    const enteringBad = !BAD_STATES.has(lastStatus) && BAD_STATES.has(status);
    const leavingBad  = BAD_STATES.has(lastStatus) && !BAD_STATES.has(status);

    // 1) Enter bad posture
    if (enteringBad) {
      episodeStartRef.current = now;
      lastRemindRef.current = now;
      showToast(message || "Posture slipped.");
    }

    // 2) Still bad → remind every 10s
    if (BAD_STATES.has(status) && episodeStartRef.current) {
      const sinceStart = now - episodeStartRef.current;
      const sinceRemind = lastRemindRef.current ? now - lastRemindRef.current : Infinity;
      if (sinceStart >= 10_000 && sinceRemind >= 10_000) {
        lastRemindRef.current = now;
        showToast(message || "Still poor posture.");
      }
    }

    // 3) Corrected within 10s
    if (leavingBad && episodeStartRef.current) {
      const sinceStart = now - episodeStartRef.current;
      if (sinceStart <= 10_000) showToast("Nice correction — back to good.");
      episodeStartRef.current = null;
      lastRemindRef.current = null;
    }

    lastStatusRef.current = status;
  }, [status, message]);

  function showToast(text: string) {
    setToast(text);
    setOpen(true);
    window.setTimeout(() => setOpen(false), 2600);
  }

  return (
    <>
      {/* Always-visible readout */}
      <div className="pp-status">
        <span className="pp-status-label">Status:</span>{" "}
        <span className="pp-status-value">{status || "unknown"}</span>
      </div>
      <div className="pp-ai-line">
        <span className="pp-ai-label">Message:</span>{" "}
        <span className="pp-ai-text">{message || ""}</span>
      </div>

      {/* Event-based toast */}
      <div className={`pp-toast ${open ? "pp-toast-in" : "pp-toast-out"}`}>
        {toast}
      </div>
    </>
  );
}
