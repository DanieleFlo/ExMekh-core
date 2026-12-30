/**
 * Inline suggestions for the chat input in ExMekh Agent.
 *
 * An overlay repeats the draft invisibly, so the browser itself places the suggested
 * words right after the caret, with the same wrapping as the textarea underneath.
 */
(function () {
    if (window.__exmekhInputSuggestion) return;

    const INPUT_SELECTOR = '.chat-input-textarea textarea';
    const COPIED_STYLES = [
        'fontFamily', 'fontSize', 'fontWeight', 'fontStyle', 'letterSpacing', 'lineHeight',
        'paddingTop', 'paddingRight', 'paddingBottom', 'paddingLeft', 'tabSize', 'textAlign',
    ];
    let debounce;
    let shown = null;
    let dismissed = false;
    let composing = false;

    function acceptsSuggestion(textarea) {
        const end = textarea.value.length;
        return !dismissed && !composing && document.activeElement === textarea && !textarea.readOnly &&
            textarea.value.trim() !== '' &&
            textarea.selectionStart === end && textarea.selectionEnd === end &&
            !textarea.closest('[inert]');
    }

    function clear() {
        if (!shown) return;
        shown.textarea.style.removeProperty('--suggestion-height');
        shown.overlay.classList.remove('exmekh-active');
        shown = null;
    }

    /** Align the overlay with the textarea; false when the words cannot be seen. */
    function layout() {
        const { textarea, overlay } = shown;
        const style = getComputedStyle(textarea);
        for (const name of COPIED_STYLES) overlay.style[name] = style[name];
        textarea.style.removeProperty('--suggestion-height');
        overlay.style.height = 'auto';
        overlay.style.width = `${textarea.clientWidth}px`;
        const needed = overlay.offsetHeight;
        // The words may start a line that the draft alone does not have yet.
        if (needed > textarea.clientHeight) {
            textarea.style.setProperty('--suggestion-height', `${needed}px`);
        }
        const parent = overlay.offsetParent?.getBoundingClientRect();
        if (!parent) return false;
        const box = textarea.getBoundingClientRect();
        overlay.style.left = `${box.left - parent.left - overlay.offsetParent.clientLeft}px`;
        overlay.style.top = `${box.top - parent.top - overlay.offsetParent.clientTop}px`;
        overlay.style.height = `${textarea.clientHeight}px`;
        shown.width = textarea.clientWidth;
        shown.height = textarea.clientHeight;
        return needed <= Math.max(textarea.clientHeight, textarea.scrollHeight);
    }

    // A selection or a server update can precede the next animation frame.
    function current() {
        if (!shown) return false;
        const { textarea, draft } = shown;
        if (textarea.isConnected && textarea.value === draft && acceptsSuggestion(textarea)) return true;
        clear();
        return false;
    }

    /** Follow the textarea while visible: the server can also change or clear it. */
    function follow() {
        if (!current()) return;
        const { textarea, overlay } = shown;
        if ((shown.width !== textarea.clientWidth || shown.height !== textarea.clientHeight) &&
            !layout()) {
            clear();
            return;
        }
        overlay.scrollTop = textarea.scrollTop;
        requestAnimationFrame(follow);
    }

    function show(draft, words) {
        const textarea = document.querySelector(INPUT_SELECTOR);
        const overlay = document.querySelector('.exmekh-input-suggestion');
        if (!textarea || !overlay || textarea.value !== draft || !acceptsSuggestion(textarea)) return;
        if (!words.trim()) {
            clear();
            return;
        }
        const following = shown !== null;
        shown = { textarea, overlay, draft, words };
        overlay.querySelector('.exmekh-suggestion-draft').textContent = draft;
        overlay.querySelector('.exmekh-suggestion-words').textContent = words;
        overlay.classList.add('exmekh-active');
        if (!layout()) clear();
        else if (!following) requestAnimationFrame(follow);
    }

    /** Use an answer while the text typed in the meantime still agrees with it. */
    function answer(draft, words) {
        const value = document.querySelector(INPUT_SELECTOR)?.value;
        if (value?.startsWith(draft) && (draft + words).startsWith(value)) {
            show(value, (draft + words).slice(value.length));
        }
    }

    function accept() {
        const { textarea, words } = shown;
        clear();
        // Preserve the browser's undo history when insertText is available.
        if (!document.execCommand('insertText', false, words)) {
            textarea.setRangeText(words, textarea.selectionStart, textarea.selectionEnd, 'end');
            textarea.dispatchEvent(new Event('input', { bubbles: true }));
        }
    }

    function draftChanged(textarea) {
        clearTimeout(debounce);
        dismissed = false;
        const suggested = shown && shown.draft + shown.words;
        const draft = textarea.value;
        // Typing the suggested letters keeps the rest visible until the new answer.
        if (suggested && draft.length > shown.draft.length && suggested.startsWith(draft)) {
            show(draft, suggested.slice(draft.length));
        } else {
            clear();
        }
        if (!acceptsSuggestion(textarea)) return;
        const delay = Number(document.querySelector('.exmekh-input-suggestion')?.dataset.debounce);
        debounce = setTimeout(() => {
            if (acceptsSuggestion(textarea)) {
                emitEvent('exmekh_input_suggestion', { draft: textarea.value });
            }
        }, delay);
    }

    function isChatInput(target) {
        return target instanceof HTMLTextAreaElement && target.matches(INPUT_SELECTOR);
    }

    document.addEventListener('input', (e) => {
        if (!isChatInput(e.target)) return;
        if (e.isComposing) clear();
        else draftChanged(e.target);
    }, true);
    document.addEventListener('compositionstart', (e) => {
        if (!isChatInput(e.target)) return;
        composing = true;
        clearTimeout(debounce);
        clear();
    }, true);
    document.addEventListener('compositionend', (e) => {
        if (!isChatInput(e.target)) return;
        composing = false;
        draftChanged(e.target);
    }, true);
    document.addEventListener('pointerdown', (e) => {
        if (e.target instanceof Element && e.target.closest('.exmekh-suggestion-tab') && current()) {
            e.preventDefault();
            accept();
        }
    });

    window.__exmekhInputSuggestion = {
        answer,
        /** Handle Tab and Escape in the chat input; true when the key was used. */
        handleKey(event) {
            if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return false;
            if (event.key !== 'Tab' && event.key !== 'Escape') return false;
            if (!current() || event.target !== shown.textarea) return false;
            event.preventDefault();
            event.stopPropagation();
            if (event.key === 'Tab') accept();
            else {
                dismissed = true;
                clearTimeout(debounce);
                clear();
            }
            return true;
        },
    };
})();
