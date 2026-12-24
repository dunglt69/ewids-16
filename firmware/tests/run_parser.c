/* Parse MAC frames from standard input and write the frame records to standard output.
 * Input: one 12-byte header per frame, then `size` bytes padded to a multiple of four. */
#include "ewids_frame.h"
#include <stdio.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

typedef struct {
    uint32_t t_us;
    uint16_t len;
    uint16_t rate;
    int16_t rssi;
    uint16_t size;
} record_t;

int main(void) {
    static uint8_t mac[65536];
    record_t r;
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
    while (fread(&r, sizeof(r), 1, stdin) == 1) {
        const size_t stored = (r.size + 3U) & ~(size_t)3;
        if (stored && fread(mac, stored, 1, stdin) != 1) {
            return 1;
        }
        const ewids_rx_t rx = {.t_us = r.t_us,
                               .mac_us = r.t_us,
                               .len = r.len,
                               .rate = r.rate,
                               .rssi = (int8_t)r.rssi,
                               .channel = 1};
        ewids_frame_t f = {0};
        if (!ewids_parse(&rx, mac, r.size, &f)) {
            f.kind = 255; /* rejected */
        }
        fwrite(&f, sizeof(f), 1, stdout);
    }
    return 0;
}
