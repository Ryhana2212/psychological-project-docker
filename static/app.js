/* Micro Psychology — frontend. Plain JavaScript, no build step, no inline code (CSP-friendly). */
(() => {
  'use strict';

  const MAX_MESSAGE_TOKENS = 700;
  const CHAT_TIMEOUT_MS = 90000;
  const DEFAULT_TITLE = 'New reflection';

  const STRINGS = {
    en: {
      topTitle: 'MICRO PSYCHOLOGY · REFLECTION',
      statusText: 'Here with you',
      sideKicker: 'A space to reflect',
      introTitle: 'Look again. Think it through.',
      introText: 'Sometimes the way we see a situation shapes how it feels. Take a breath, and we can explore another angle together.',
      newChat: 'New reflection',
      historyLabel: 'Your conversations',
      emptyHistory: 'No saved conversations yet.',
      privacyNote: 'A thoughtful space for learning and self-reflection. Not a replacement for professional care.',
      welcomeKicker: 'Start wherever you are',
      welcomeTitle: 'What’s on your mind today?',
      welcomeText: 'You don’t have to have it figured out. Share what’s happening, and we’ll take it one thought at a time.',
      chipOne: 'I feel overwhelmed',
      chipTwo: 'Help me unpack something',
      chipThree: 'I’m facing a decision',
      placeholder: 'Write what’s coming up for you…',
      hint: 'Enter to send · Shift + Enter for a new line',
      signOut: 'Sign out',
      themeToLight: '☼ Light mode',
      themeToDark: '☾ Dark mode',
      switchLanguage: 'العربية',
      collapseMenu: 'Collapse conversations',
      expandMenu: 'Expand conversations',
      openMenu: 'Open conversations',
      closeMenu: 'Close conversations',
      deleteChat: 'Delete conversation',
      deleteConfirm: 'Delete this conversation and its history permanently?',
      you: 'You',
      companion: 'Reflection companion',
      thinking: 'Thinking…',
      stillWorking: 'Still working through your question…',
      invalidInput: 'Please check the highlighted details and try again.',
      invalidReply: 'The server returned an unexpected reply. Please try again.',
      networkError: 'Could not connect. Check your connection and try again.',
      timeout: 'This reply timed out. Please try again.',
      serviceError: 'The service is temporarily unavailable. Please wait a moment, then try again.',
      genericError: 'The message could not be sent. Please try again.',
      signIn: 'Please sign in again.',
      tokenMessage: 'Message: {n} / 700 estimated tokens',
      tokenMessageOver: 'Message is too long: {n} / 700 estimated tokens.',
      tokenToday: 'Today: {used} / {limit} · {left} left',
      tokenDailyEmpty: 'Daily limit reached. It resets at midnight ({tz}).',
      tokenShorten: 'Only {left} estimated tokens remain today. Shorten your message.',
      tokenLoading: 'Loading today’s allowance…',
      authKicker: 'Private reflection space',
      loginTitle: 'Welcome back',
      loginDescription: 'Sign in to see your conversations.',
      registerTitle: 'Create your account',
      registerDescription: 'Use a password or passphrase of at least 12 characters.',
      emailLabel: 'Email',
      passwordLabel: 'Password',
      login: 'Sign in',
      register: 'Create account',
      toRegister: 'New here? Create an account',
      toLogin: 'Already have an account? Sign in'
    },
    ar: {
      topTitle: 'علم النفس · تأمل',
      statusText: 'أنا هنا معك',
      sideKicker: 'مساحة للتأمل',
      introTitle: 'انظر مجددًا. وفكّر بهدوء.',
      introText: 'أحيانًا تؤثر طريقتنا في رؤية الموقف على شعورنا تجاهه. خذ نفسًا، ويمكننا استكشاف زاوية أخرى معًا.',
      newChat: 'تأمل جديد',
      historyLabel: 'محادثاتك',
      emptyHistory: 'لا توجد محادثات محفوظة بعد.',
      privacyNote: 'مساحة للتعلّم والتأمل الذاتي، وليست بديلًا عن الرعاية المتخصصة.',
      welcomeKicker: 'ابدأ من حيث أنت',
      welcomeTitle: 'ما الذي يشغل بالك اليوم؟',
      welcomeText: 'ليس عليك أن تعرف كل الإجابات. أخبرني بما يحدث، وسنتأمله معًا خطوة خطوة.',
      chipOne: 'أشعر بالضغط',
      chipTwo: 'ساعدني على فهم ما حدث',
      chipThree: 'أفكر في قرار',
      placeholder: 'اكتب ما يشغل بالك…',
      hint: 'Enter للإرسال · Shift + Enter لسطر جديد',
      signOut: 'تسجيل الخروج',
      themeToLight: '☼ الوضع الفاتح',
      themeToDark: '☾ الوضع الداكن',
      switchLanguage: 'English',
      collapseMenu: 'طي المحادثات',
      expandMenu: 'توسيع المحادثات',
      openMenu: 'فتح المحادثات',
      closeMenu: 'إغلاق المحادثات',
      deleteChat: 'حذف المحادثة',
      deleteConfirm: 'هل تريد حذف هذه المحادثة وسجلها نهائيًا؟',
      you: 'أنت',
      companion: 'رفيق التأمل',
      thinking: 'أفكّر…',
      stillWorking: 'ما زلت أبحث عن إجابة مناسبة…',
      invalidInput: 'يرجى مراجعة البيانات المطلوبة ثم المحاولة مرة أخرى.',
      invalidReply: 'وصل رد غير متوقع من الخادم. حاول مرة أخرى.',
      networkError: 'تعذّر الاتصال. تحقق من الإنترنت وحاول مرة أخرى.',
      timeout: 'انتهت مهلة الرد. حاول مرة أخرى.',
      serviceError: 'الخدمة غير متاحة مؤقتًا. انتظر قليلًا ثم حاول مرة أخرى.',
      genericError: 'تعذّر إرسال الرسالة. حاول مرة أخرى.',
      signIn: 'يرجى تسجيل الدخول مرة أخرى.',
      tokenMessage: 'الرسالة: {n} / ٧٠٠ رمز تقريبي',
      tokenMessageOver: 'الرسالة طويلة جدًا: {n} / ٧٠٠ رمز تقريبي.',
      tokenToday: 'اليوم: {used} / {limit} · المتبقي {left}',
      tokenDailyEmpty: 'وصلت إلى حد اليوم. يتجدد عند منتصف الليل ({tz}).',
      tokenShorten: 'لم يتبقَّ اليوم سوى {left} رمز تقريبي. اختصر رسالتك.',
      tokenLoading: 'جارٍ تحميل حد اليوم…',
      authKicker: 'مساحة خاصة للتأمل',
      loginTitle: 'مرحبًا بعودتك',
      loginDescription: 'سجّل الدخول لعرض محادثاتك.',
      registerTitle: 'أنشئ حسابك',
      registerDescription: 'استخدم كلمة مرور أو عبارة مرور من 12 حرفًا على الأقل.',
      emailLabel: 'البريد الإلكتروني',
      passwordLabel: 'كلمة المرور',
      login: 'تسجيل الدخول',
      register: 'إنشاء حساب',
      toRegister: 'مستخدم جديد؟ أنشئ حسابًا',
      toLogin: 'لديك حساب؟ سجّل الدخول'
    }
  };

  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;
  const appShell = $('appShell');
  const authScreen = $('authScreen');
  const messagesEl = $('messages');
  const welcomeEl = $('welcome');
  const input = $('messageInput');
  const sendButton = $('sendButton');
  const sidebar = $('sidebar');
  const scrim = $('scrim');
  const sidebarToggle = $('sidebarToggle');
  const mobileQuery = window.matchMedia('(max-width: 800px)');

  let language = 'en';
  let theme = 'dark';
  let authMode = 'login';
  let chats = [];
  let activeId = null;
  let usage = null;
  let usageTimer = null;
  let busy = false;

  class ApiError extends Error {
    constructor(message, status) {
      super(message);
      this.status = status;
    }
  }

  const t = (key, vars = {}) => {
    const text = (STRINGS[language] && STRINGS[language][key]) || STRINGS.en[key] || key;
    return text.replace(/\{(\w+)\}/g, (_, name) => (name in vars ? formatNumber(vars[name]) : ''));
  };

  const formatNumber = (value) => Number(value).toLocaleString(language === 'ar' ? 'ar' : 'en');

  const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  // Token estimate matches the server: UTF-16 length divided by 3, rounded up.
  const estimateTokens = (text) => (text ? Math.max(1, Math.ceil(text.length / 3)) : 0);

  // ----- Networking -----

  function messageFromResponse(status, data) {
    const detail = data && data.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return t('invalidInput');
    if (status === 401) return t('signIn');
    if (status >= 500) return t('serviceError');
    return t('genericError');
  }

  async function api(path, { method = 'GET', body, timeout = 20000 } = {}) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeout);
    try {
      const response = await fetch(path, {
        method,
        credentials: 'same-origin',
        headers: body ? { 'Content-Type': 'application/json' } : undefined,
        body: body ? JSON.stringify(body) : undefined,
        signal: controller.signal
      });
      const text = await response.text();
      let data = null;
      try {
        data = text ? JSON.parse(text) : null;
      } catch (_) {
        data = null; // Proxies can return HTML; handled below.
      }
      if (!response.ok) throw new ApiError(messageFromResponse(response.status, data), response.status);
      return data;
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (error.name === 'AbortError') throw new ApiError(t('timeout'), 0);
      throw new ApiError(t('networkError'), 0);
    } finally {
      clearTimeout(timer);
    }
  }

  // ----- Theme and language -----

  function applyTheme(next) {
    theme = next;
    root.dataset.theme = next;
    document.querySelector('meta[name="theme-color"]').content = next === 'dark' ? '#15191d' : '#f3f0e8';
    $('themeToggle').textContent = t(next === 'dark' ? 'themeToLight' : 'themeToDark');
    $('themeToggle').setAttribute('aria-label', next === 'dark' ? 'Switch to light mode' : 'Switch to dark mode');
    safeStorage('set', 'reflection-theme', next);
  }

  function applyLanguage(next) {
    language = next;
    root.lang = next;
    root.dir = next === 'ar' ? 'rtl' : 'ltr';
    document.querySelectorAll('[data-i18n]').forEach((node) => {
      node.textContent = t(node.dataset.i18n);
    });
    document.querySelectorAll('[data-i18n-placeholder]').forEach((node) => {
      node.placeholder = t(node.dataset.i18nPlaceholder);
    });
    document.querySelectorAll('[data-prompt-en]').forEach((node) => {
      node.dataset.prompt = next === 'ar' ? node.dataset.promptAr : node.dataset.promptEn;
    });
    $('languageToggle').textContent = t('switchLanguage');
    $('authLanguageToggle').textContent = t('switchLanguage');
    input.dir = 'auto';
    applyTheme(theme);
    renderAuthCopy();
    syncSidebar();
    renderHistory();
    updateComposer();
    safeStorage('set', 'reflection-language', next);
  }

  function safeStorage(action, key, value) {
    try {
      if (action === 'get') return localStorage.getItem(key);
      localStorage.setItem(key, value);
    } catch (_) {
      // Private browsing can block storage; the app still works without saved preferences.
    }
    return null;
  }

  // ----- Auth -----

  function renderAuthCopy() {
    const registering = authMode === 'register';
    $('authTitle').textContent = t(registering ? 'registerTitle' : 'loginTitle');
    $('authDescription').textContent = t(registering ? 'registerDescription' : 'loginDescription');
    $('authSubmit').textContent = t(registering ? 'register' : 'login');
    $('authModeToggle').textContent = t(registering ? 'toLogin' : 'toRegister');
    $('authPassword').minLength = registering ? 12 : 8;
    $('authPassword').autocomplete = registering ? 'new-password' : 'current-password';
    document.querySelectorAll('#authScreen [data-i18n]').forEach((node) => {
      node.textContent = t(node.dataset.i18n);
    });
  }

  function showAuth(message = '') {
    appShell.hidden = true;
    authScreen.hidden = false;
    $('authError').textContent = message;
    $('accountEmail').textContent = '';
    chats = [];
    activeId = null;
    messagesEl.replaceChildren();
    clearTimeout(usageTimer);
    renderAuthCopy();
  }

  async function submitAuth(event) {
    event.preventDefault();
    const form = $('authForm');
    $('authError').textContent = '';
    if (!form.checkValidity()) {
      form.reportValidity();
      return;
    }
    $('authSubmit').disabled = true;
    try {
      await api(`/auth/${authMode}`, {
        method: 'POST',
        body: { email: $('authEmail').value.trim(), password: $('authPassword').value }
      });
      await enterApp();
    } catch (error) {
      $('authError').textContent = error.message;
    } finally {
      $('authSubmit').disabled = false;
    }
  }

  async function enterApp() {
    const me = await api('/auth/me');
    $('accountEmail').textContent = me.email;
    authScreen.hidden = true;
    appShell.hidden = false;
    await Promise.all([refreshUsage(), loadConversations()]);
    if (chats.length) openChat(chats[0].id);
    else await newChat();
  }

  async function signOut() {
    await api('/auth/logout', { method: 'POST' }).catch(() => {});
    authMode = 'login';
    showAuth();
  }

  // ----- Usage meter -----

  async function refreshUsage() {
    usage = await api('/token-usage');
    clearTimeout(usageTimer);
    const delay = Date.parse(usage.daily_reset_at) - Date.now() + 1000;
    if (delay > 0) {
      usageTimer = setTimeout(() => refreshUsage().catch(() => {}), Math.min(delay, 2147483647));
    }
    updateComposer();
  }

  function updateComposer() {
    const estimated = estimateTokens(input.value);
    const remaining = usage ? usage.daily_tokens_remaining : null;
    const messageTooLong = estimated >= MAX_MESSAGE_TOKENS;
    const dailyEmpty = remaining !== null && remaining <= 0;
    const overRemaining = remaining !== null && estimated > remaining;
    const meter = $('tokenMeter');

    let line;
    if (messageTooLong) line = t('tokenMessageOver', { n: estimated });
    else if (!usage) line = t('tokenLoading');
    else if (dailyEmpty) line = t('tokenDailyEmpty', { tz: usage.timezone });
    else if (overRemaining) line = t('tokenShorten', { left: remaining });
    else line = `${t('tokenMessage', { n: estimated })}\n${t('tokenToday', {
      used: usage.daily_tokens_used, limit: usage.daily_token_limit, left: remaining
    })}`;

    meter.textContent = line;
    meter.classList.toggle('limit', messageTooLong || dailyEmpty || overRemaining);
    sendButton.disabled = busy || messageTooLong || dailyEmpty || overRemaining;
  }

  // ----- Conversations -----

  async function loadConversations() {
    const data = await api('/conversations');
    chats = (data.conversations || []).map((chat) => ({
      id: chat.thread_id,
      title: chat.title,
      updatedAt: (chat.updated_at || 0) * 1000,
      messages: chat.messages || []
    }));
    renderHistory();
  }

  function displayTitle(chat) {
    return chat.title === DEFAULT_TITLE ? t('newChat') : chat.title;
  }

  function renderHistory() {
    const list = $('historyList');
    list.replaceChildren();
    if (!chats.length) {
      list.append(el('div', 'history-empty', t('emptyHistory')));
      return;
    }
    chats.forEach((chat) => {
      const row = el('div', 'history-row');
      const item = el('button', `history-item${chat.id === activeId ? ' active' : ''}`, displayTitle(chat));
      item.type = 'button';
      item.title = displayTitle(chat);
      item.addEventListener('click', () => {
        if (!busy) openChat(chat.id);
      });
      const remove = el('button', 'history-delete', '×');
      remove.type = 'button';
      remove.title = t('deleteChat');
      remove.setAttribute('aria-label', t('deleteChat'));
      remove.addEventListener('click', () => deleteChat(chat));
      row.append(item, remove);
      list.append(row);
    });
  }

  async function deleteChat(chat) {
    if (busy || !window.confirm(t('deleteConfirm'))) return;
    const wasActive = chat.id === activeId;
    try {
      await api(`/conversations/${encodeURIComponent(chat.id)}`, { method: 'DELETE' });
      await loadConversations();
      if (wasActive) {
        if (chats.length) openChat(chats[0].id);
        else await newChat();
      }
    } catch (error) {
      showNotice(error.message);
    }
  }

  function openChat(id) {
    const chat = chats.find((item) => item.id === id);
    if (!chat) return;
    activeId = id;
    renderMessages(chat.messages);
    renderHistory();
    closeMobileSidebar();
    updateComposer();
  }

  async function newChat() {
    const data = await api('/new-session', { method: 'POST' });
    chats.unshift({ id: data.thread_id, title: DEFAULT_TITLE, updatedAt: Date.now(), messages: [] });
    openChat(data.thread_id);
    input.focus();
  }

  function renderMessages(list) {
    messagesEl.replaceChildren();
    welcomeEl.hidden = list.length > 0;
    list.forEach((message) => appendMessage(message.role, message.text));
    scrollToEnd();
  }

  // ----- Messages -----

  function appendMessage(role, text, { pending = false } = {}) {
    const turn = el('div', `turn ${role}`);
    const who = el('div', 'who', role === 'user' ? t('you') : t('companion'));
    const bubble = el('div', pending ? 'bubble pending' : 'bubble');
    bubble.dir = 'auto';
    if (role === 'bot') renderAssistantText(bubble, text);
    else bubble.textContent = text;
    turn.append(who, bubble);
    messagesEl.append(turn);
    scrollToEnd();
    return { node: turn, bubble };
  }

  function scrollToEnd() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function appendInline(parent, text) {
    const pattern = /\*\*([^*]+)\*\*|\*([^*\n]+)\*/g;
    let cursor = 0;
    for (const match of text.matchAll(pattern)) {
      if (match.index > cursor) parent.append(text.slice(cursor, match.index));
      if (match[1] !== undefined) parent.append(el('strong', '', match[1]));
      else parent.append(el('em', '', match[2]));
      cursor = match.index + match[0].length;
    }
    if (cursor < text.length) parent.append(text.slice(cursor));
  }

  // Safe rendering of a small Markdown subset: paragraphs, lists, bold, and italics.
  // Text is inserted with textContent, so model output can never run as HTML.
  function renderAssistantText(bubble, text) {
    bubble.replaceChildren();
    const bullet = /^[-*•]\s+/;
    const numbered = /^\d+[.)]\s+/;
    const blocks = String(text || '').replace(/\r\n?/g, '\n').trim().split(/\n{2,}/);

    for (const block of blocks) {
      const lines = block.split('\n').map((line) => line.trim()).filter(Boolean);
      if (!lines.length) continue;

      if (lines.every((line) => bullet.test(line) || numbered.test(line))) {
        const list = el(numbered.test(lines[0]) ? 'ol' : 'ul');
        for (const line of lines) {
          const item = el('li');
          appendInline(item, line.replace(numbered, '').replace(bullet, ''));
          list.append(item);
        }
        bubble.append(list);
      } else {
        const paragraph = el('p');
        lines.forEach((line, index) => {
          if (index) paragraph.append(el('br'));
          appendInline(paragraph, line);
        });
        bubble.append(paragraph);
      }
    }
  }

  function showNotice(message) {
    $('composerNotice').textContent = message;
  }

  // ----- Sending -----

  function setBusy(value) {
    busy = value;
    updateComposer();
  }

  async function sendMessage(value) {
    const message = value.trim();
    if (!message || busy || !activeId) return;
    const estimated = estimateTokens(message);
    if (estimated >= MAX_MESSAGE_TOKENS || (usage && estimated > usage.daily_tokens_remaining)) {
      updateComposer();
      return;
    }

    const chat = chats.find((item) => item.id === activeId);
    showNotice('');
    welcomeEl.hidden = true;
    const userTurn = appendMessage('user', message);
    input.value = '';
    autoResize();
    const pending = appendMessage('bot', t('thinking'), { pending: true });
    setBusy(true);

    const slowTimer = setTimeout(() => {
      pending.bubble.textContent = t('stillWorking');
    }, 12000);

    try {
      const data = await api('/chat', {
        method: 'POST',
        body: { message, thread_id: activeId },
        timeout: CHAT_TIMEOUT_MS
      });
      if (!data || typeof data.reply !== 'string') throw new ApiError(t('invalidReply'), 502);

      pending.bubble.classList.remove('pending');
      renderAssistantText(pending.bubble, data.reply);
      if (Number.isInteger(data.daily_tokens_used)) {
        usage = {
          daily_tokens_used: data.daily_tokens_used,
          daily_tokens_remaining: data.daily_tokens_remaining,
          daily_token_limit: data.daily_token_limit,
          daily_reset_at: data.daily_reset_at,
          timezone: data.timezone
        };
      }
      if (chat) {
        chat.messages.push({ role: 'user', text: message }, { role: 'bot', text: data.reply });
        if (chat.title === DEFAULT_TITLE) chat.title = message.slice(0, 72) + (message.length > 72 ? '…' : '');
        chat.updatedAt = Date.now();
      }
      renderHistory();
    } catch (error) {
      // Put the user's text back so nothing they wrote is lost, and remove the failed exchange.
      userTurn.node.remove();
      pending.node.remove();
      input.value = message;
      autoResize();
      showNotice(error.message);
      if (error.status === 401) showAuth(t('signIn'));
      else refreshUsage().catch(() => {});
    } finally {
      clearTimeout(slowTimer);
      setBusy(false);
      if (authScreen.hidden) input.focus();
    }
  }

  function autoResize() {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  }

  // ----- Sidebar -----

  function closeMobileSidebar() {
    sidebar.classList.remove('open');
    syncSidebar();
  }

  function syncSidebar() {
    const isMobile = mobileQuery.matches;
    if (isMobile) {
      appShell.classList.remove('collapsed');
    } else {
      sidebar.classList.remove('open');
      appShell.classList.toggle('collapsed', safeStorage('get', 'perspective-sidebar-collapsed') === 'true');
    }
    const collapsed = appShell.classList.contains('collapsed');
    const open = isMobile && sidebar.classList.contains('open');
    scrim.hidden = !open;

    const label = isMobile
      ? t(open ? 'closeMenu' : 'openMenu')
      : t(collapsed ? 'expandMenu' : 'collapseMenu');
    sidebarToggle.textContent = isMobile && open ? '×' : (collapsed ? '»' : '«');
    sidebarToggle.setAttribute('aria-label', label);
    sidebarToggle.setAttribute('aria-expanded', String(isMobile ? open : !collapsed));
    sidebarToggle.title = label;
  }

  function toggleSidebar() {
    if (mobileQuery.matches) {
      sidebar.classList.toggle('open');
    } else {
      const collapsed = !appShell.classList.contains('collapsed');
      safeStorage('set', 'perspective-sidebar-collapsed', String(collapsed));
    }
    syncSidebar();
  }

  // ----- Events -----

  function bindEvents() {
    $('authForm').addEventListener('submit', submitAuth);
    $('authModeToggle').addEventListener('click', () => {
      authMode = authMode === 'login' ? 'register' : 'login';
      $('authError').textContent = '';
      renderAuthCopy();
    });
    $('authLanguageToggle').addEventListener('click', () => applyLanguage(language === 'en' ? 'ar' : 'en'));
    $('languageToggle').addEventListener('click', () => applyLanguage(language === 'en' ? 'ar' : 'en'));
    $('themeToggle').addEventListener('click', () => applyTheme(theme === 'dark' ? 'light' : 'dark'));
    $('logoutButton').addEventListener('click', signOut);
    $('newChat').addEventListener('click', () => {
      if (!busy) newChat().catch((error) => showNotice(error.message));
    });
    $('composer').addEventListener('submit', (event) => {
      event.preventDefault();
      sendMessage(input.value);
    });
    input.addEventListener('input', () => {
      autoResize();
      updateComposer();
    });
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        sendMessage(input.value);
      }
    });
    document.querySelectorAll('.chip').forEach((chip) => {
      chip.addEventListener('click', () => sendMessage(chip.dataset.prompt));
    });
    sidebarToggle.addEventListener('click', toggleSidebar);
    scrim.addEventListener('click', closeMobileSidebar);
    mobileQuery.addEventListener('change', syncSidebar);
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape' && sidebar.classList.contains('open')) closeMobileSidebar();
    });
  }

  // ----- Start -----

  function init() {
    const savedTheme = safeStorage('get', 'reflection-theme');
    const savedLanguage = safeStorage('get', 'reflection-language');
    applyLanguage(savedLanguage === 'ar' ? 'ar' : 'en');
    applyTheme(savedTheme === 'light' ? 'light' : 'dark');
    bindEvents();
    syncSidebar();
    enterApp().catch((error) => {
      showAuth(error.status === 401 ? '' : error.message);
    });
  }

  init();
})();
