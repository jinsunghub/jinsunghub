"use strict";
fetch("/api/review/public-config", {cache: "no-store"})
  .then(response => {
    if (!response.ok) throw new Error("public config unavailable");
    return response.json();
  })
  .then(config => {
    const chatBase = new URL(config.chat_url);
    for (const link of document.querySelectorAll("a[data-chat-path]")) {
      link.href = new URL(link.dataset.chatPath, chatBase).href;
    }
  })
  .catch(() => {});
