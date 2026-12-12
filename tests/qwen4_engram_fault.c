#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static ssize_t (*real_pread)(int, void *, size_t, off_t);
static ssize_t (*real_pread_chk)(int, void *, size_t, off_t, size_t);
static struct stat engram;
static const char *fault;
static const char *hold;
static const char *reading;

__attribute__((constructor))
static void init(void) {
    real_pread = dlsym(RTLD_NEXT, "pread");
    real_pread_chk = dlsym(RTLD_NEXT, "__pread_chk");
    const char *shard = getenv("DS4_TEST_ENGRAM_SHARD");
    const char *trigger = getenv("DS4_TEST_ENGRAM_FAULT");
    if (shard && trigger && stat(shard, &engram) == 0) {
        fault = trigger;
        hold = getenv("DS4_TEST_ENGRAM_HOLD");
        reading = getenv("DS4_TEST_ENGRAM_READING");
    }
}

static int intercept_read(int fd) {
    const int failing = fault && access(fault, F_OK) == 0;
    const int holding = hold && reading && access(hold, F_OK) == 0;
    struct stat input;
    if ((!failing && !holding) || fstat(fd, &input) != 0 ||
        input.st_dev != engram.st_dev || input.st_ino != engram.st_ino) return 0;
    if (failing) {
        static const char message[] = "qwen4-engram-fault: injected EIO\n";
        (void)write(STDERR_FILENO, message, sizeof(message) - 1);
        errno = EIO;
        return 1;
    }
    const int marker = open(reading, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
    if (marker >= 0) close(marker);
    for (unsigned i = 0; i < 10000 && access(hold, F_OK) == 0; ++i) usleep(1000);
    return 0;
}

ssize_t pread(int fd, void *buffer, size_t count, off_t offset) {
    if (intercept_read(fd)) return -1;
    return real_pread(fd, buffer, count, offset);
}

ssize_t __pread_chk(int fd, void *buffer, size_t count, off_t offset, size_t capacity) {
    if (intercept_read(fd)) return -1;
    return real_pread_chk(fd, buffer, count, offset, capacity);
}
