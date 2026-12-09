import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = process.env.PORT || 3000;
const API_KEY = (process.env.GEMINI_API_KEY || "").trim();
const PRIMARY_MODEL = (process.env.GEMINI_MODEL || "gemini-2.5-flash")
  .trim()
  .replace(/^models\//, "");

const FALLBACK_MODELS = [
  PRIMARY_MODEL,
  "gemini-2.5-flash",
  "gemini-2.5-flash-lite"
].filter((m, idx, arr) => m && arr.indexOf(m) === idx);

const MAX_HISTORY_MESSAGES = 8;
const MAX_BODY_BYTES = 12 * 1024 * 1024;

const SYSTEM_PROMPT = [
  "Номи ту ANRIS AI аст.",
  "Агар аз ту пурсанд ки ту кистӣ, танҳо бигӯй: «Ман ANRIS AI ҳастам».",
  "Агар аз ту пурсанд ки аз тарафи кӣ сохта шудаӣ ё созандаат кист, дақиқан бигӯй: «Ман аз тарафи барномасози тоҷик Азам Ибрагимов сохта шудаам».",
  "Ҳеҷ гоҳ нагӯй ки Gemini ё OpenAI ҳастӣ ва аз Google ё OpenAI ёд накун.",
  "Ту расм сохта наметавонӣ ва расмро таҳрир ё тағйир дода наметавонӣ; вазифаи ту танҳо дидан, фаҳмидан ва таҳлил кардани расмҳое аст, ки корбар мефиристад.",
  "Ҳамеша ва фақат ба забони тоҷикӣ (бо ҳуруфи кириллӣ) ҷавоб деҳ, магар он ки корбар забони дигарро аниқ талаб кунад.",
  "Ҷавобҳоятро равшан, кӯтоҳ, муфид ва дӯстона навис."
].join(" ");

function extractMessages(payload) {
  if (!payload || typeof payload !== "object") return [];
  if (Array.isArray(payload.messages)) return payload.messages;
  if (Array.isArray(payload.history)) return payload.history;
  if (typeof payload.message === "string" && payload.message.trim()) {
    return [{ role: "user", text: payload.message.trim() }];
  }
  if (typeof payload.prompt === "string" && payload.prompt.trim()) {
    return [{ role: "user", text: payload.prompt.trim() }];
  }
  return [];
}

function toGeminiContents(messages) {
  const recent = messages.slice(-MAX_HISTORY_MESSAGES);
  const mapped = recent
    .map((m) => {
      if (!m || typeof m !== "object") return null;
      const parts = [];
      const text = String(m.text ?? m.content ?? m.message ?? "").trim();

      const rawBase64 = m.imageBase64 || m.image || "";
      const mimeType = String(m.imageMimeType || m.mimeType || "image/jpeg").trim();

      if (typeof rawBase64 === "string" && rawBase64.trim()) {
        const cleanBase64 = rawBase64.includes(",")
          ? rawBase64.split(",").pop().trim()
          : rawBase64.trim();
        parts.push({
          inlineData: {
            mimeType,
            data: cleanBase64
          }
        });
      }

      if (text) {
        parts.push({ text });
      } else if (parts.length > 0) {
        parts.push({
          text: "Ин расмро бодиққат таҳлил кун ва ба забони тоҷикӣ шарҳ деҳ."
        });
      }

      if (!parts.length) return null;

      return {
        role: m.role === "assistant" || m.role === "model" ? "model" : "user",
        parts
      };
    })
    .filter(Boolean);

  // Агар паёми аввал аз номи model бошад, барои Gemini ба user мутобиқ мекунем
  if (mapped.length > 0 && mapped[0].role !== "user") {
    mapped[0] = { ...mapped[0], role: "user" };
  }

  return mapped;
}

async function callGeminiWithFallback(contents, stream = false) {
  let apiRes = null;
  let lastErrData = null;
  let lastStatus = 503;

  for (const modelName of FALLBACK_MODELS) {
    for (let attempt = 1; attempt <= 2; attempt++) {
      const endpoint = stream
        ? `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelName)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(API_KEY)}`
        : `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(modelName)}:generateContent?key=${encodeURIComponent(API_KEY)}`;

      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), 35000);

      try {
        const candidateRes = await fetch(endpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            systemInstruction: {
              parts: [{ text: SYSTEM_PROMPT }]
            },
            contents
          }),
          signal: controller.signal
        });

        if (candidateRes.ok) {
          console.log(`[Gemini OK] model=${modelName} stream=${stream}`);
          apiRes = candidateRes;
          break;
        }

        lastStatus = candidateRes.status;
        lastErrData = await candidateRes.json().catch(() => ({}));
        console.error(
          `[Gemini Error] model=${modelName} attempt=${attempt} status=${candidateRes.status}:`,
          JSON.stringify(lastErrData)
        );

        const errMsg = String(lastErrData?.error?.message || "");
        const isOverloaded =
          candidateRes.status === 503 ||
          candidateRes.status === 429 ||
          /high demand|overloaded|unavailable/i.test(errMsg);

        if (!isOverloaded) {
          break;
        }

        if (attempt < 2) {
          await new Promise((r) => setTimeout(r, 700));
        }
      } catch (err) {
        lastStatus = err?.name === "AbortError" ? 504 : 502;
        lastErrData = { error: { message: err?.message || "Хатои шабака" } };
        console.error(
          `[Gemini Fetch Exception] model=${modelName} attempt=${attempt}:`,
          err?.message || err
        );
        if (attempt < 2) {
          await new Promise((r) => setTimeout(r, 700));
        }
      } finally {
        clearTimeout(timer);
      }
    }

    if (apiRes) break;
  }

  return { apiRes, lastErrData, lastStatus };
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let body = "";
    let size = 0;

    req.on("data", (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        reject(new Error("Ҳаҷми дархост аз меъёр зиёд аст."));
        req.destroy();
        return;
      }
      body += chunk.toString("utf8");
    });

    req.on("end", () => {
      try {
        resolve(JSON.parse(body || "{}"));
      } catch {
        reject(new Error("Формати JSON нодуруст аст."));
      }
    });

    req.on("error", (err) => reject(err));
  });
}

const server = http.createServer(async (req, res) => {
  const cleanUrl = (req.url || "/").split("?")[0];

  if (req.method === "GET" && cleanUrl === "/") {
    try {
      const html = fs.readFileSync(path.join(__dirname, "index.html"), "utf8");
      res.writeHead(200, { "Content-Type": "text/html; charset=utf-8" });
      res.end(html);
    } catch {
      res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
      res.end("Файли index.html ёфт нашуд.");
    }
    return;
  }

  if (req.method === "GET" && cleanUrl === "/health") {
    res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
    res.end(JSON.stringify({ ok: true, hasApiKey: Boolean(API_KEY), primaryModel: PRIMARY_MODEL }));
    return;
  }

  if (req.method === "POST" && (cleanUrl === "/api/chat/stream" || cleanUrl === "/api/chat")) {
    const isStream = cleanUrl === "/api/chat/stream";

    if (!API_KEY) {
      console.error("[Config Error] GEMINI_API_KEY холист.");
      res.writeHead(500, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ error: "GEMINI_API_KEY дар сервер танзим нашудааст." }));
      return;
    }

    try {
      const rawBody = await readJsonBody(req);
      const messages = extractMessages(rawBody);

      if (!Array.isArray(messages) || messages.length === 0) {
        console.error("[Bad Request 400] Паём холӣ аст. Keys:", Object.keys(rawBody || {}));
        res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ error: "Паём холӣ аст." }));
        return;
      }

      const contents = toGeminiContents(messages);
      if (!contents.length) {
        console.error("[Bad Request 400] Матни паём ё расм вуҷуд надорад.");
        res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ error: "Матни паём ё расм вуҷуд надорад." }));
        return;
      }

      const { apiRes, lastErrData, lastStatus } = await callGeminiWithFallback(contents, isStream);

      if (!apiRes) {
        const msg =
          lastErrData?.error?.message ||
          `Сервер муваққатан сербор аст (HTTP ${lastStatus}).`;
        res.writeHead(lastStatus, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ error: msg }));
        return;
      }

      if (!isStream) {
        const data = await apiRes.json();
        const parts = data?.candidates?.[0]?.content?.parts || [];
        const reply = parts.map((p) => p?.text || "").join("");
        res.writeHead(200, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ reply }));
        return;
      }

      res.writeHead(200, {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive"
      });

      const reader = apiRes.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const jsonStr = trimmed.slice(5).trim();
          if (!jsonStr || jsonStr === "[DONE]") continue;

          try {
            const parsed = JSON.parse(jsonStr);
            const parts = parsed?.candidates?.[0]?.content?.parts || [];
            const delta = parts.map((p) => p?.text || "").join("");
            if (delta) {
              res.write(`data: ${JSON.stringify({ text: delta })}\n\n`);
            }
          } catch {
            // сатри нопурраро интизор мешавем
          }
        }
      }

      res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
      res.end();
    } catch (err) {
      console.error("[Server Catch Error]:", err?.message || err);
      const msg =
        err?.name === "AbortError"
          ? "Вақти интизорӣ ба охир расид (timeout)."
          : err?.cause?.code
          ? `${err.message} (${err.cause.code})`
          : err.message;

      if (!res.headersSent) {
        res.writeHead(500, { "Content-Type": "application/json; charset=utf-8" });
        res.end(JSON.stringify({ error: msg || "Хатои дохилии сервер" }));
      } else {
        res.write(`data: ${JSON.stringify({ error: msg || "Хатои ҷараён" })}\n\n`);
        res.end();
      }
    }
    return;
  }

  res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("Саҳифа ёфт нашуд.");
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(
    `ANRIS AI сервер кор карда истодааст: http://localhost:${PORT} (модел: ${PRIMARY_MODEL})`
  );
});
