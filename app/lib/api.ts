export async function checkPosture(imageDataUrl: string) {
  const api = process.env.NEXT_PUBLIC_POSTURE_API || "http://127.0.0.1:8000";
  const blob = await (await fetch(imageDataUrl)).blob();
  const form = new FormData();
  form.append("frame", new File([blob], "frame.jpg", { type: "image/jpeg" }));

  const res = await fetch(`${api}/ingest_frame`, { method: "POST", body: form });
  if (!res.ok) throw new Error(`ingest_frame ${res.status}`);
  const json = await res.json();
  return {
    status: json?.status ?? "unknown",
    message: json?.message ?? "",
    persistSeconds: typeof json?.persist_seconds === "number" ? json.persist_seconds : 0,
  };
}
