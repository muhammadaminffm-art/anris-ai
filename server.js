import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = process.env.PORT || 3000;
const API_KEY = process.env.GEMINI_API_KEY;
const PRIMARY_MODEL = (process.env.GEMINI_MODEL || "gemini-3.5-flash-lite").replace(/^models\//, "");
const FALLBACK_MODELS = [PRIMARY_MODEL, "gemini-2.5-flash", "gemini-3.5-flash", "gemini-2.5-flash-lite"]
  .filter((m, idx, arr) => m && arr.indexOf(m) === idx);
const MAX_HISTORY_MESSAGES = 8;

const SYSTEM_PROMPT = [
  "Номи ту ANRIS AI аст.",
  "Агар аз ту пурсанд ки ту кистӣ, танҳо бигӯй: «Ман ANRIS AI ҳастам».",
  "Агар аз ту пурсанд ки аз тарафи кӣ сохта шудаӣ ё созандаат кист, дақиқан бигӯй: «Ман аз тарафи барномасози тоҷик Азам Ибрагимов сохта шудаам».",
  "Ҳеҷ гоҳ нагӯй ки Gemini ё OpenAI ҳастӣ ва аз Google ё OpenAI ёд накун.",
  "Ту расм сохта наметавонӣ ва расмро таҳрир ё тағйир дода наметавонӣ; вазифаи ту танҳо дидан, фаҳмидан ва таҳлил кардани расмҳое аст, ки корбар мефиристад.",
  "Ҳамеша ва фақат ба забони тоҷикӣ (бо ҳуруфи кириллӣ) ҷавоб деҳ, магар он ки корбар забони дигарро аниқ талаб кунад.",
  "Ҷавобҳоятро равшан, кӯтоҳ, муфид ва дӯстона навис."
].join(" ");

function toGeminiContents(messages) {
  const recent = messages.slice(-MAX_HISTORY_MESSAGES);
  return recent.map(m => {
    const parts = [];
    const text = String(m.text || "").trim();

    if (m.imageBase64 && m.imageMimeType) {
      parts.push({
        inlineData: {
          mimeType: String(m.imageMimeType),
          data: String(m.imageBase64)
        }
      });
    }

    if (text) {
      parts.push({ text });
    } else if (m.imageBase64) {
      parts.push({ text: "Ин расмро бодиққат таҳлил кун ва ба забони тоҷикӣ шарҳ деҳ." });
    }

    return {
      role: m.role === "user" ? "user" : "model",
      parts
    };
  }).filter(item => item.parts.length > 0);
}

async function requestGeminiStream(model, contents) {
  const streamUrl = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(API_KEY)}`;

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 35000);

  try {
    return await fetch(streamUrl, {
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
  } finally {
    clearTimeout(timer);
  }
}

const server = http.createServer(async (req, res) => {
  if (req.method === "GET" && req.url === "/") {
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

  if (req.method === "POST" && req.url === "/api/chat/stream") {
    if (!API_KEY) {
      res.writeHead(500, { "Content-Type": "application/json; charset=utf-8" });
      res.end(JSON.stringify({ error: "GEMINI_API_KEY дар сервер танзим нашудааст." }));
      return;
    }

    let body = "";
    req.on("data", chunk => {
      body += chunk.toString();
    });

    req.on("end", async () => {
      try {
        const { messages } = JSON.parse(body || "{}");
        if (!Array.isArray(messages) || messages.length === 0) {
          res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
          res.end(JSON.stringify({ error: "Паём холӣ аст." }));
          return;
        }

        const contents = toGeminiContents(messages);
        if (!contents.length) {
          res.writeHead(400, { "Content-Type": "application/json; charset=utf-8" });
          res.end(JSON.stringify({ error: "Матни паём ё расм вуҷуд надорад." }));
          return;
        }

        let apiRes = null;
        let lastErrData = null;
        let lastStatus = 503;

        for (const modelName of FALLBACK_MODELS) {
          for (let attempt = 1; attempt <= 2; attempt++) {
            const candidateRes = await requestGeminiStream(modelName, contents);
            if (candidateRes.ok) {
              apiRes = candidateRes;
              break;
            }

            lastStatus = candidateRes.status;
            lastErrData = await candidateRes.json().catch(() => ({}));
            const errMsg = String(lastErrData?.error?.message || "");
            const isOverloaded = candidateRes.status === 503 || candidateRes.status === 429 || /high demand|overloaded|unavailable/i.test(errMsg);

            if (!isOverloaded) {
              break;
            }

            if (attempt < 2) {
              await new Promise(r => setTimeout(r, 700));
            }
          }

          if (apiRes) break;
        }

        if (!apiRes) {
          const msg = lastErrData?.error?.message || `Сервер муваққатан сербор аст (HTTP ${lastStatus}).`;
          res.writeHead(lastStatus, { "Content-Type": "application/json; charset=utf-8" });
          res.end(JSON.stringify({ error: msg }));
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
              const delta = parsed.candidates?.[0]?.content?.parts?.[0]?.text || "";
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
        const msg = err?.name === "AbortError"
          ? "Вақти интизорӣ ба охир расид (timeout)."
          : (err?.cause?.code ? `${err.message} (${err.cause.code})` : err.message);

        if (!res.headersSent) {
          res.writeHead(500, { "Content-Type": "application/json; charset=utf-8" });
          res.end(JSON.stringify({ error: msg || "Хатои дохилии сервер" }));
        } else {
          res.write(`data: ${JSON.stringify({ error: msg || "Хатои ҷараён" })}\n\n`);
          res.end();
        }
      }
    });
    return;
  }

  res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("Саҳифа ёфт нашуд.");
});

server.listen(PORT, "0.0.0.0", () => {
  console.log(`ANRIS AI сервер кор карда истодааст: http://localhost:${PORT} (модел: ${PRIMARY_MODEL})`);
});