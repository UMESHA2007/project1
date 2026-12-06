/**
 * IntelliFAQ AI — Frontend Chat Controller
 *
 * Connects the responsive HTML/CSS chat interface to the Flask NLP backend
 * (/api/chat, /api/faqs, /api/health), manages chat history, typing animations,
 * suggested question filters, and responsive drawer navigation.
 */

(() => {
    "use strict";

    const STORAGE_KEY = "intellifaq_chat_history_v1";
    const QUICK_CHIP_COUNT = 6;

    // DOM References
    const chatMessages = document.getElementById("chatMessages");
    const chatForm = document.getElementById("chatForm");
    const userInput = document.getElementById("userInput");
    const sendBtn = document.getElementById("sendBtn");
    const clearChatBtn = document.getElementById("clearChatBtn");
    const charCounter = document.getElementById("charCounter");
    const engineStatus = document.getElementById("engineStatus");
    const statusLabel = engineStatus.querySelector(".status-label");

    const topicsSidebar = document.getElementById("topicsSidebar");
    const sidebarBackdrop = document.getElementById("sidebarBackdrop");
    const toggleTopicsBtn = document.getElementById("toggleTopicsBtn");
    const closeSidebarBtn = document.getElementById("closeSidebarBtn");
    const categoryFilters = document.getElementById("categoryFilters");
    const faqSuggestionsList = document.getElementById("faqSuggestionsList");
    const faqCountText = document.getElementById("faqCountText");
    const quickChipsContainer = document.getElementById("quickChipsContainer");

    // Application State
    let allFaqs = [];
    let categories = [];
    let activeCategory = "All";
    let isWaitingForReply = false;
    let chatHistory = [];

    // =========================================================
    // Initialization
    // =========================================================
    document.addEventListener("DOMContentLoaded", async () => {
        bindEvents();
        loadStoredHistory();
        await Promise.all([checkEngineHealth(), loadSuggestedFaqs()]);
        updateCharCounter();
        userInput.focus();
    });

    function bindEvents() {
        chatForm.addEventListener("submit", handleFormSubmit);

        // Send on Enter, allow newline on Shift+Enter
        userInput.addEventListener("keydown", (event) => {
            if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                if (!isWaitingForReply && userInput.value.trim()) {
                    chatForm.requestSubmit();
                }
            }
        });

        // Auto-resize textarea & update character counter
        userInput.addEventListener("input", () => {
            autoResizeInput();
            updateCharCounter();
        });

        clearChatBtn.addEventListener("click", resetChat);

        // Mobile sidebar drawer controls
        toggleTopicsBtn.addEventListener("click", openSidebar);
        closeSidebarBtn.addEventListener("click", closeSidebar);
        sidebarBackdrop.addEventListener("click", closeSidebar);

        document.addEventListener("keydown", (event) => {
            if (event.key === "Escape") {
                closeSidebar();
            }
        });
    }

    // =========================================================
    // Backend API Calls
    // =========================================================
    async function checkEngineHealth() {
        try {
            const response = await fetch("/api/health");
            if (!response.ok) throw new Error("Health check failed");
            const data = await response.json();
            engineStatus.classList.remove("offline");
            statusLabel.textContent = `Online (${data.faq_count} FAQs)`;
        } catch (error) {
            engineStatus.classList.add("offline");
            statusLabel.textContent = "Offline";
        }
    }

    async function loadSuggestedFaqs() {
        try {
            const response = await fetch("/api/faqs");
            if (!response.ok) throw new Error("Failed to load FAQs");
            const data = await response.json();

            allFaqs = Array.isArray(data.faqs) ? data.faqs : [];
            categories = ["All", ...(Array.isArray(data.categories) ? data.categories : [])];

            faqCountText.textContent = `${allFaqs.length} curated Q&As across ${Math.max(0, categories.length - 1)} topics`;
            renderCategoryFilters();
            renderSidebarSuggestions();
            renderQuickChips();
        } catch (error) {
            faqCountText.textContent = "Unable to load FAQ suggestions";
        }
    }

    async function sendQuestion(questionText) {
        const trimmed = questionText.trim();
        if (!trimmed || isWaitingForReply) return;

        isWaitingForReply = true;
        setInputDisabled(true);
        closeSidebar();

        const userMsg = {
            sender: "user",
            text: trimmed,
            timestamp: new Date().toISOString(),
        };
        appendMessage(userMsg, true);

        userInput.value = "";
        autoResizeInput();
        updateCharCounter();

        const typingRow = showTypingIndicator();
        const clientStart = performance.now();

        try {
            const response = await fetch("/api/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ message: trimmed }),
            });

            const data = await response.json();
            const totalRoundTripMs = performance.now() - clientStart;

            // Keep the typing animation visible briefly so transitions feel natural
            const minAnimationMs = 260;
            if (totalRoundTripMs < minAnimationMs) {
                await delay(minAnimationMs - totalRoundTripMs);
            }

            removeTypingIndicator(typingRow);

            if (!response.ok) {
                appendMessage(
                    {
                        sender: "bot",
                        text: data.error || "Something went wrong. Please try again.",
                        isError: true,
                        timestamp: new Date().toISOString(),
                    },
                    true
                );
                return;
            }

            const botMsg = {
                sender: "bot",
                text: data.answer,
                matched: Boolean(data.matched),
                matchedQuestion: data.matched_question || null,
                category: data.category || null,
                confidence: typeof data.confidence === "number" ? data.confidence : 0,
                responseTimeMs:
                    typeof data.response_time_ms === "number"
                        ? data.response_time_ms
                        : Math.round(totalRoundTripMs),
                timestamp: data.timestamp || new Date().toISOString(),
            };
            appendMessage(botMsg, true);
        } catch (error) {
            removeTypingIndicator(typingRow);
            appendMessage(
                {
                    sender: "bot",
                    text: "Could not reach the Flask server. Make sure the backend is running and try again.",
                    isError: true,
                    timestamp: new Date().toISOString(),
                },
                true
            );
        } finally {
            isWaitingForReply = false;
            setInputDisabled(false);
            userInput.focus();
        }
    }

    // =========================================================
    // Form & History Management
    // =========================================================
    function handleFormSubmit(event) {
        event.preventDefault();
        const message = userInput.value.trim();
        if (message) {
            sendQuestion(message);
        }
    }

    function loadStoredHistory() {
        try {
            const saved = localStorage.getItem(STORAGE_KEY);
            if (saved) {
                const parsed = JSON.parse(saved);
                if (Array.isArray(parsed) && parsed.length > 0) {
                    chatHistory = parsed;
                    renderWelcomeMessage(false);
                    chatHistory.forEach((msg) => renderMessageBubble(msg));
                    scrollToBottom();
                    return;
                }
            }
        } catch (error) {
            chatHistory = [];
        }
        renderWelcomeMessage(true);
    }

    function saveHistory() {
        try {
            localStorage.setItem(STORAGE_KEY, JSON.stringify(chatHistory));
        } catch (error) {
            // Ignore storage quota errors
        }
    }

    function resetChat() {
        if (isWaitingForReply) return;
        chatHistory = [];
        try {
            localStorage.removeItem(STORAGE_KEY);
        } catch (error) {
            // Ignore storage errors
        }
        chatMessages.innerHTML = "";
        renderWelcomeMessage(true);
        userInput.value = "";
        autoResizeInput();
        updateCharCounter();
        userInput.focus();
    }

    // =========================================================
    // Rendering Messages & Welcome Card
    // =========================================================
    function renderWelcomeMessage(scroll = true) {
        const row = document.createElement("div");
        row.className = "message-row bot";

        const avatar = document.createElement("div");
        avatar.className = "avatar bot-avatar";
        avatar.textContent = "AI";

        const content = document.createElement("div");
        content.className = "message-content";

        const bubble = document.createElement("div");
        bubble.className = "bubble welcome-bubble";

        const title = document.createElement("div");
        title.className = "welcome-title";
        title.textContent = "Welcome to IntelliFAQ AI!";

        const body = document.createElement("p");
        body.textContent =
            "Ask me anything about Python, Java, HTML & CSS, Artificial Intelligence, Machine Learning, NLP, Databases, or Computer Science. Pick a topic below or type your own question:";

        const starterPrompts = [
            "What is TF-IDF and why is it used in NLP?",
            "Difference between list and tuple in Python?",
            "What is the difference between SQL and NoSQL databases?",
            "What is Big O notation in Computer Science?",
        ];

        const topicButtons = document.createElement("div");
        topicButtons.className = "welcome-topics";
        starterPrompts.forEach((prompt) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "welcome-topic-btn";
            btn.textContent = prompt;
            btn.addEventListener("click", () => sendQuestion(prompt));
            topicButtons.appendChild(btn);
        });

        bubble.appendChild(title);
        bubble.appendChild(body);
        bubble.appendChild(topicButtons);

        const meta = document.createElement("div");
        meta.className = "message-meta";
        meta.textContent = "IntelliFAQ Assistant • Ready";

        content.appendChild(bubble);
        content.appendChild(meta);
        row.appendChild(avatar);
        row.appendChild(content);

        chatMessages.appendChild(row);
        if (scroll) scrollToBottom();
    }

    function appendMessage(messageObj, persist) {
        if (persist) {
            chatHistory.push(messageObj);
            saveHistory();
        }
        renderMessageBubble(messageObj);
        scrollToBottom();
    }

    function renderMessageBubble(msg) {
        const isUser = msg.sender === "user";
        const row = document.createElement("div");
        row.className = `message-row ${isUser ? "user" : "bot"}`;

        const avatar = document.createElement("div");
        avatar.className = `avatar ${isUser ? "user-avatar" : "bot-avatar"}`;
        avatar.textContent = isUser ? "You" : "AI";

        const content = document.createElement("div");
        content.className = "message-content";

        const bubble = document.createElement("div");
        bubble.className = "bubble";
        if (!isUser && msg.isError) {
            bubble.classList.add("error-bubble");
        } else if (!isUser && msg.matched === false) {
            bubble.classList.add("fallback-bubble");
        }
        bubble.textContent = msg.text;

        const meta = document.createElement("div");
        meta.className = "message-meta";

        const timeStr = formatTime(msg.timestamp);
        const timeSpan = document.createElement("span");
        timeSpan.textContent = timeStr;
        meta.appendChild(timeSpan);

        if (!isUser && !msg.isError) {
            if (msg.matched && msg.category) {
                const catBadge = document.createElement("span");
                catBadge.className = "meta-badge category";
                catBadge.textContent = msg.category;
                meta.appendChild(catBadge);
            }

            if (msg.matched && typeof msg.confidence === "number") {
                const confBadge = document.createElement("span");
                confBadge.className = "meta-badge confidence";
                confBadge.textContent = `${Math.round(msg.confidence * 100)}% match`;
                confBadge.title = msg.matchedQuestion
                    ? `Matched FAQ: "${msg.matchedQuestion}"`
                    : "Cosine similarity score";
                meta.appendChild(confBadge);
            }

            if (typeof msg.responseTimeMs === "number") {
                const speedBadge = document.createElement("span");
                speedBadge.className = "meta-badge speed";
                speedBadge.textContent = `⚡ ${msg.responseTimeMs.toFixed(1)} ms`;
                speedBadge.title = "NLP processing & similarity matching time";
                meta.appendChild(speedBadge);
            }
        }

        content.appendChild(bubble);
        content.appendChild(meta);
        row.appendChild(avatar);
        row.appendChild(content);

        chatMessages.appendChild(row);
    }

    function showTypingIndicator() {
        const row = document.createElement("div");
        row.className = "message-row bot typing-row";
        row.setAttribute("aria-label", "Chatbot is typing");

        const avatar = document.createElement("div");
        avatar.className = "avatar bot-avatar";
        avatar.textContent = "AI";

        const content = document.createElement("div");
        content.className = "message-content";

        const bubble = document.createElement("div");
        bubble.className = "bubble typing-bubble";

        for (let i = 0; i < 3; i += 1) {
            const dot = document.createElement("span");
            dot.className = "typing-dot";
            bubble.appendChild(dot);
        }

        content.appendChild(bubble);
        row.appendChild(avatar);
        row.appendChild(content);
        chatMessages.appendChild(row);
        scrollToBottom();
        return row;
    }

    function removeTypingIndicator(typingRow) {
        if (typingRow && typingRow.parentNode) {
            typingRow.parentNode.removeChild(typingRow);
        }
    }

    // =========================================================
    // Suggested Questions & Filters
    // =========================================================
    function renderCategoryFilters() {
        categoryFilters.innerHTML = "";
        categories.forEach((category) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = `category-pill${category === activeCategory ? " active" : ""}`;
            btn.textContent = category;
            btn.setAttribute("role", "tab");
            btn.setAttribute("aria-selected", String(category === activeCategory));
            btn.addEventListener("click", () => {
                activeCategory = category;
                renderCategoryFilters();
                renderSidebarSuggestions();
            });
            categoryFilters.appendChild(btn);
        });
    }

    function renderSidebarSuggestions() {
        faqSuggestionsList.innerHTML = "";
        const filtered =
            activeCategory === "All"
                ? allFaqs
                : allFaqs.filter((faq) => faq.category === activeCategory);

        filtered.forEach((faq) => {
            const item = document.createElement("button");
            item.type = "button";
            item.className = "faq-suggestion-item";

            const cat = document.createElement("span");
            cat.className = "faq-item-category";
            cat.textContent = faq.category;

            const q = document.createElement("span");
            q.className = "faq-item-question";
            q.textContent = faq.question;

            item.appendChild(cat);
            item.appendChild(q);
            item.addEventListener("click", () => sendQuestion(faq.question));
            faqSuggestionsList.appendChild(item);
        });
    }

    function renderQuickChips() {
        quickChipsContainer.innerHTML = "";
        // Pick one representative FAQ from distinct categories for quick access
        const seenCategories = new Set();
        const picks = [];

        for (const faq of allFaqs) {
            if (!seenCategories.has(faq.category)) {
                seenCategories.add(faq.category);
                picks.push(faq);
                if (picks.length >= QUICK_CHIP_COUNT) break;
            }
        }

        picks.forEach((faq) => {
            const chip = document.createElement("button");
            chip.type = "button";
            chip.className = "quick-chip";
            chip.textContent = faq.question;
            chip.addEventListener("click", () => sendQuestion(faq.question));
            quickChipsContainer.appendChild(chip);
        });
    }

    // =========================================================
    // UI Helpers
    // =========================================================
    function openSidebar() {
        topicsSidebar.classList.add("open");
        sidebarBackdrop.classList.add("visible");
        toggleTopicsBtn.setAttribute("aria-expanded", "true");
    }

    function closeSidebar() {
        topicsSidebar.classList.remove("open");
        sidebarBackdrop.classList.remove("visible");
        toggleTopicsBtn.setAttribute("aria-expanded", "false");
    }

    function setInputDisabled(disabled) {
        userInput.disabled = disabled;
        sendBtn.disabled = disabled;
    }

    function autoResizeInput() {
        userInput.style.height = "auto";
        userInput.style.height = `${Math.min(userInput.scrollHeight, 120)}px`;
    }

    function updateCharCounter() {
        const len = userInput.value.length;
        charCounter.textContent = `${len} / 1000`;
    }

    function scrollToBottom() {
        requestAnimationFrame(() => {
            chatMessages.scrollTop = chatMessages.scrollHeight;
        });
    }

    function formatTime(isoString) {
        try {
            const date = isoString ? new Date(isoString) : new Date();
            return date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
        } catch (error) {
            return "";
        }
    }

    function delay(ms) {
        return new Promise((resolve) => setTimeout(resolve, ms));
    }
})();
