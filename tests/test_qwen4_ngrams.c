#define DS4_NO_GPU
#ifndef __APPLE__
#include <pthread.h>
static int test_pthread_create(pthread_t *, const pthread_attr_t *, void *(*)(void *), void *);
#define pthread_create test_pthread_create
#endif
#include "../ds4.c"
#ifndef __APPLE__
#undef pthread_create
static int thread_budget = -1;
static int test_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                               void *(*start)(void *), void *arg) {
    if (!thread_budget) return EAGAIN;
    if (thread_budget > 0) thread_budget--;
    return pthread_create(thread,attr,start,arg);
}
#endif
#include <assert.h>
#include <sys/wait.h>

static void u32(FILE *f, uint32_t n) { assert(fwrite(&n, 4, 1, f) == 1); }
static void u64(FILE *f, uint64_t n) { assert(fwrite(&n, 8, 1, f) == 1); }
static void str(FILE *f, const char *s) { u64(f, strlen(s)); assert(fwrite(s, strlen(s), 1, f) == 1); }

static void split_metadata(FILE *f, uint16_t index, uint16_t count, uint32_t total) {
    str(f, "split.no"); u32(f, GGUF_VALUE_UINT16);
    assert(fwrite(&index, sizeof(index), 1, f) == 1);
    str(f, "split.count"); u32(f, GGUF_VALUE_UINT16);
    assert(fwrite(&count, sizeof(count), 1, f) == 1);
    str(f, "split.tensors.count"); u32(f, GGUF_VALUE_INT32); u32(f, total);
}

static FILE *split_fixture(const char *path, uint64_t metadata,
                           uint16_t index, uint16_t count, uint32_t total) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 1); u64(f, 3 + metadata);
    split_metadata(f, index, count, total);
    return f;
}

static void split_backbone_fixture(const char *path, uint32_t file_type) {
    FILE *f = split_fixture(path, 3, 0, 2, 2);
    str(f, "general.architecture"); u32(f, GGUF_VALUE_STRING); str(f, "qwen4exp");
    str(f, "qwen4exp.embedding_length"); u32(f, GGUF_VALUE_UINT32);
    u32(f, DS4_SHAPE_QWEN4_35B_A3B.n_embd);
    str(f, "general.file_type"); u32(f, GGUF_VALUE_UINT32); u32(f, file_type);
    str(f, "token_embd.weight");
    u32(f, 2); u64(f, 1); u64(f, 1); u32(f, DS4_TENSOR_F32); u64(f, 0);
    assert(!fseeko(f, (off_t)align_up(ftello(f), 32), SEEK_SET));
    u32(f, 0x3f800000);
    assert(!fclose(f));
}

static void split_ple_fixture(const char *path, uint16_t index, uint16_t count,
                              uint32_t total, uint32_t rows, uint16_t scale) {
    FILE *f = split_fixture(path, 0, index, count, total);
    str(f, "per_layer_token_embd.weight");
    u32(f, 2); u64(f, 128); u64(f, rows); u32(f, DS4_TENSOR_Q8_0); u64(f, 0);
    const uint64_t data = align_up(ftello(f), 32);
    int8_t quants[32];
    memset(quants, 1, sizeof(quants));
    assert(!fseeko(f, (off_t)(data + 4ull * 34 * (rows - 1)), SEEK_SET));
    for (size_t i = 0; i < 4; i++) {
        assert(fwrite(&scale, sizeof(scale), 1, f) == 1);
        assert(fwrite(quants, sizeof(quants), 1, f) == 1);
    }
    assert(!fclose(f));
}

static void expect_split_open_failure(const char *backbone, const char *ple) {
    const pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        ds4_model m;
        model_open_with_ple(&m, backbone, ple, false, false);
        _exit(0);
    }
    int status;
    assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 1);
}

static void test_split_ple(void) {
    enum { GGUF_MOSTLY_Q8_0 = 7, GGUF_MOSTLY_Q6_K = 18 };
    char dir[] = "/tmp/ds4-qwen-ple-XXXXXX";
    assert(mkdtemp(dir));
    char backbone[128], shard[128], override[128];
    snprintf(backbone, sizeof(backbone), "%s/model-00001-of-00002.gguf", dir);
    snprintf(shard, sizeof(shard), "%s/model-00002-of-00002.gguf", dir);
    snprintf(override, sizeof(override), "%s/replacement.gguf", dir);
    const uint32_t row = 32000000;
    split_backbone_fixture(backbone, GGUF_MOSTLY_Q8_0);
    split_ple_fixture(shard, 1, 2, 2, row + 1, 0x3c00);
    split_ple_fixture(override, 0, 1, 882, row + 1, 0x4000);
    ds4_model m;
    model_open(&m, backbone, false, false);
    assert(m.n_tensors == 1 && m.size == m.file_size && m.max_tensor_bytes == 4);
    assert(m.ngram_fd != m.fd && m.ngram_tensor == model_find_tensor(&m, "per_layer_token_embd.weight"));
    float out[128];
    assert(qwen4_ngram_row(&m, row, out) && out[0] == 1.0f && out[127] == 1.0f);
    model_close(&m);

    assert(!unlink(shard));
    const char *mode = getenv("DS4_QWEN4_ENGRAM_MODE");
    char *saved_mode = mode ? strdup(mode) : NULL;
    assert(!mode || saved_mode);
    const char *modes[] = {"pread", "mmap", "cached"};
    for (size_t i = 0; i < sizeof(modes) / sizeof(*modes); i++) {
        assert(setenv("DS4_QWEN4_ENGRAM_MODE", modes[i], 1) == 0);
        model_open_with_ple(&m, backbone, override, false, false);
        float first[128];
        assert(qwen4_ngram_row(&m, row, first) && first[0] == 2.0f && first[127] == 2.0f);
        assert(qwen4_ngram_row(&m, row, out) && memcmp(first, out, sizeof(first)) == 0);
        model_close(&m);
    }
    assert(saved_mode ? setenv("DS4_QWEN4_ENGRAM_MODE", saved_mode, 1) == 0 :
                        unsetenv("DS4_QWEN4_ENGRAM_MODE") == 0);
    free(saved_mode);
    expect_split_open_failure(backbone, NULL);

    split_ple_fixture(override, 1, 2, 3, row + 1, 0x4000);
    expect_split_open_failure(backbone, override);
    split_ple_fixture(override, 1, 2, 2, row + 1, 0x4000);
    model_open_with_ple(&m, backbone, override, false, false);
    model_close(&m);

    split_backbone_fixture(backbone, GGUF_MOSTLY_Q6_K);
    expect_split_open_failure(backbone, override);
    assert(!unlink(override) && !unlink(backbone) && !rmdir(dir));
}

static void test_packed_ple(void) {
    char path[] = "/tmp/ds4-qwen-ple-quant-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0);
    ds4_tensor t = {.ndim = 2, .dim = {32, 2}, .abs_offset = 64};
    ds4_model m = {.ngram_fd = fd, .ngram_tensor = &t};
    float out[32];
    const uint32_t types[] = {DS4_TENSOR_Q8_0, DS4_TENSOR_IQ4_NL, DS4_TENSOR_Q5_1};
    for (size_t n = 0; n < sizeof(types) / sizeof(types[0]); n++) {
        t.type = types[n];
        uint64_t bytes;
        assert(tensor_nbytes(t.type, t.dim[0], &bytes));
        uint8_t block[34] = {0, 0x38}; /* half 0.5 */
        if (t.type == DS4_TENSOR_Q8_0) {
            for (int i = 0; i < 32; i++) block[2+i] = (uint8_t)(i-16);
        } else if (t.type == DS4_TENSOR_IQ4_NL) {
            memset(block + 2, 0xf0, 16);
        } else {
            block[3] = 0xc8; /* half -8 */
            block[4] = 1;    /* high bit for value zero */
            memset(block + 8, 0xf0, 16);
        }
        assert(pwrite(fd, block, bytes, (off_t)(t.abs_offset + bytes)) == (ssize_t)bytes);
        assert(qwen4_ngram_row(&m, 1, out));
        for (int i = 0; i < 32; i++) {
            const float expected = t.type == DS4_TENSOR_Q8_0 ? 0.5f * (i-16) :
                t.type == DS4_TENSOR_IQ4_NL ? (i < 16 ? -63.5f : 56.5f) :
                i == 0 ? 0.0f : i < 16 ? -8.0f : -0.5f;
            assert(out[i] == expected);
        }
        block[1] = 0x7c; /* half infinity */
        assert(pwrite(fd, block, bytes, (off_t)(t.abs_offset + bytes)) == (ssize_t)bytes);
        assert(!qwen4_ngram_row(&m, 1, out) && errno == EDOM);
    }
    assert(!close(fd) && !unlink(path));
}

static uint16_t value(size_t row, size_t col) {
    const uint16_t edge[] = {0, 0x8000, 1, 0x8001, 0x007f, 0x0080, 0x3f80, 0xbf80, 0x7f7f};
    return col < sizeof(edge)/sizeof(*edge) ? edge[col] : (uint16_t)(0x3000 + (row*17+col) % 4096);
}

static void fixture(const char *path, bool bad_alignment, uint32_t type) {
    FILE *f = fopen(path, "wb");
    assert(f);
    assert(fwrite("GGUF", 4, 1, f) == 1);
    u32(f, 3); u64(f, 2); u64(f, 1);
    str(f, "general.architecture"); u32(f, 8); str(f, "qwen4exp");
    str(f, "token_embd.weight"); u32(f, 2); u64(f, 1); u64(f, 1); u32(f, 0); u64(f, 0);
    str(f, "per_layer_token_embd.weight"); u32(f, 2); u64(f, 160); u64(f, 1000); u32(f, type);
    uint64_t start = ((uint64_t)ftell(f) + 8 + 31) / 32 * 32;
    u64(f, 65536 - start + (bad_alignment ? 1 : 0));
    assert(!fseek(f, (long)start, SEEK_SET));
    u32(f, 0x3f800000);
    assert(!fseek(f, 65536, SEEK_SET));
    for (size_t r = 0; r < 1000; r++) {
        for (size_t c = 0; c < 160; c++) {
            uint16_t v = value(r, c);
            uint8_t bytes[2] = {v & 255, v >> 8};
            assert(fwrite(bytes, 2, 1, f) == 1);
        }
    }
    if (bad_alignment) fputc(0, f);
    assert(!fclose(f));
}

int main(void) {
    test_split_ple();
    test_packed_ple();
    char path[] = "/tmp/ds4-qwen-ngrams-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    fixture(path, false, 30);
    ds4_model m;
    model_open(&m, path, false, false);
    assert(m.size == 65536 && m.file_size == 65536 + 320000);
    assert(m.ngram_fd >= 0 && m.ngram_tensor && m.max_tensor_bytes == 4);
    assert(*(const float *)tensor_data(&m, model_find_tensor(&m, "token_embd.weight")) == 1.0f);
    enum { N = 9001 };
    uint32_t *rows = malloc(N * sizeof(*rows));
    float *out = malloc((size_t)N * 160 * sizeof(*out));
    assert(rows && out);
    for (size_t i = 0; i < N; i++) rows[i] = (i * 173u) % 1000;
    rows[1] = rows[0]; rows[N-1] = 999;
    const size_t sizes[] = {0,16,255,256,257,4095,4096,4097,N};
    for (size_t ni = 0; ni < sizeof(sizes)/sizeof(*sizes); ni++) {
        size_t n = sizes[ni];
        assert(qwen4_ngram_read(&m, rows, n, out));
        for (size_t i = 0; i < n; i++) {
            for (size_t c = 0; c < 160; c++) {
                uint32_t bits, expected = (uint32_t)value(rows[i], c) << 16;
                memcpy(&bits, out + i*160+c, 4);
                assert(bits == expected);
            }
        }
    }
#ifndef __APPLE__
    const int budgets[] = {0,1,7};
    for (size_t bi = 0; bi < sizeof(budgets)/sizeof(*budgets); bi++) {
        thread_budget = budgets[bi];
        memset(out,0xff,(size_t)N*160*sizeof(*out));
        assert(qwen4_ngram_read(&m,rows,N,out));
        for (size_t i = 0; i < N; i++) for (size_t c = 0; c < 160; c++) {
            uint32_t bits;
            memcpy(&bits,out+i*160+c,4);
            assert(bits == (uint32_t)value(rows[i],c)<<16);
        }
    }
    thread_budget = -1;
#endif
    uint32_t invalid = 1000;
    assert(!qwen4_ngram_read(&m, &invalid, 1, out) && errno == EINVAL);
    assert(!qwen4_ngram_read(&m, rows, SIZE_MAX, out) && errno == EINVAL);
    assert(!qwen4_ngram_read(&m, NULL, 1, out) && errno == EINVAL);
    fd = open(path, O_WRONLY);
    assert(fd >= 0);
    uint8_t nan[2] = {0xc0, 0x7f};
    assert(pwrite(fd, nan, 2, 65536) == 2);
    uint32_t first = 0;
    assert(!qwen4_ngram_read(&m, &first, 1, out) && errno == EDOM);
    assert(!qwen4_ngram_read(&m, rows, N, out) && errno == EDOM);
    uint16_t zero = 0;
    assert(pwrite(fd,&zero,2,65536) == 2);
    assert(qwen4_ngram_read(&m,rows,N,out));
    assert(!ftruncate(fd, 65536 + 320000 - 1));
    uint32_t last = 999;
    assert(!qwen4_ngram_read(&m, &last, 1, out) && errno == EIO);
    assert(!qwen4_ngram_read(&m,rows,N,out) && errno == EIO);
    close(fd);
    model_close(&m);
    assert(m.ngram_fd == -1 && !m.ngram_tensor);
    for (int bad = 0; bad < 4; bad++) {
        fixture(path, bad == 0, bad == 1 ? 1 : bad == 2 ? 3 : 30);
        if (bad == 3) assert(!truncate(path, 65536 + 320000 - 1));
        pid_t pid = fork();
        assert(pid >= 0);
        if (!pid) { model_open(&m, path, false, false); _exit(0); }
        int status;
        assert(waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) != 0);
    }
    free(rows); free(out); unlink(path);
    puts("Qwen BF16 n-grams: disk-only mapping, exact reads, batches and errors OK");
    return 0;
}
