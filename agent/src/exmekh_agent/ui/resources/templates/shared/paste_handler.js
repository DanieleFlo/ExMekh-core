(e) => {
    if (e.clipboardData?.files?.length) {
        e.preventDefault();
        window.__exmekhUploadFiles(e.clipboardData.files);
        return;
    }
    const text = (e.clipboardData || window.clipboardData)?.getData('text') || '';
    if (text.length > {{ paste_char_threshold }}) {
        emit({text: text.replace(/\r\n?/g, '\n'), start: e.target.selectionStart});
    }
}
