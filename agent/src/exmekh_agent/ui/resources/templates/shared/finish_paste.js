const field = getHtmlElement({{ element_id }});
const session = {{ session_id | tojson }};
const start = {{ start }};
const text = {{ pasted_text | tojson }};
if (!field || (session !== null && field.closest('[data-session-id]')?.dataset.sessionId !== session)) return false;
if (field.value.slice(start, start + text.length) !== text) return false;
field.setRangeText({{ replacement | tojson }}, start, start + text.length, 'preserve');
field.dispatchEvent(new Event('input', {bubbles: true}));
return true;
