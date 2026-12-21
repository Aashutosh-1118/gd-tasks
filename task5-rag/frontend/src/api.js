const API = import.meta.env.VITE_API_URL ?? "";

async function request(path, options) {
  let res;
  try {
    res = await fetch(`${API}${path}`, options);
  } catch {
    throw new Error("Cannot reach the server. Is the backend running on port 8000?");
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail)) detail = body.detail.map((d) => d.msg).join("; ");
    } catch {
      /* keep default message */
    }
    throw new Error(detail);
  }
  return res.json();
}

export const getHealth = () => request("/api/health");

export function sendChat({ message, history, filters }) {
  const clean = {
    company: filters.company?.trim() || null,
    date_from: filters.dateFrom || null,
    date_to: filters.dateTo || null,
  };
  return request("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, history, filters: clean }),
  });
}
