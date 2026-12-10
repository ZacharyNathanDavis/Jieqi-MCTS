"""Apply optional per-selfplay-thread CPU pinning to the copied ABJ source."""
from pathlib import Path
import sys

def patch(path):
    source=Path(path).read_text(encoding='utf-8')
    replacements=[
        ('#include <vector>', '#include <vector>\n#include <cerrno>\n#include <cstring>\n#if defined(__linux__)\n#include <sched.h>\n#endif'),
        ('    int threads = 1;', '    int threads = 1;\n    std::vector<int> cpus;'),
        ('    std::string policyOut;', '    std::string policyOut;\n    std::string gameInfo;'),
        ('        else if (key == "policyout") is >> cfg.policyOut;', '        else if (key == "policyout") is >> cfg.policyOut;\n        else if (key == "gameinfo") is >> cfg.gameInfo;'),
        ('        else if (key == "seed") is >> cfg.seed;', '''        else if (key == "cpus") {
            std::string list;
            is >> list;
            std::replace(list.begin(), list.end(), ',', ' ');
            std::istringstream values(list);
            int cpu;
            while (values >> cpu) cfg.cpus.push_back(cpu);
        }
        else if (key == "seed") is >> cfg.seed;'''),
        ('    FILE* f = std::fopen(cfg.out.c_str(), "ab");', '''    if (!cfg.cpus.empty()) {
#if defined(__linux__)
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        if (cfg.cpus.size() != std::size_t(cfg.threads) ||
            sched_getaffinity(0, sizeof(allowed), &allowed) != 0) {
            std::printf("info string ERROR invalid affinity CPU list\\n"); return;
        }
        std::vector<int> sorted = cfg.cpus;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            std::printf("info string ERROR duplicate affinity CPU\\n"); return;
        }
        for (int cpu : cfg.cpus) if (cpu < 0 || cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &allowed)) {
            std::printf("info string ERROR affinity CPU is outside allowed set\\n"); return;
        }
#else
        std::printf("info string ERROR per-worker affinity requires Linux\\n"); return;
#endif
    }
    FILE* f = std::fopen(cfg.out.c_str(), "ab");'''),
        ('    auto work = [&] {', '''    FILE* gameInfo = cfg.gameInfo.empty() ? nullptr : std::fopen(cfg.gameInfo.c_str(), "wb");
    if (!cfg.gameInfo.empty() && !gameInfo) {
        std::printf("info string ERROR cannot open game seed metadata\\n");
        std::fclose(f); if (policyFile) std::fclose(policyFile); return;
    }
    uint64_t writtenRecords = 0;
    std::atomic<bool> affinityFailed{false};
    auto work = [&](int worker) {
#if defined(__linux__)
        if (!cfg.cpus.empty()) {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cfg.cpus[worker], &mask);
            if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
                affinityFailed = true;
                std::lock_guard<std::mutex> lock(fileMutex);
                std::printf("info string ERROR worker %d affinity failed: %s\\n", worker, std::strerror(errno));
                std::fflush(stdout);
                return;
            }
            cpu_set_t actual;
            CPU_ZERO(&actual);
            if (sched_getaffinity(0, sizeof(actual), &actual) != 0 ||
                CPU_COUNT(&actual) != 1 || !CPU_ISSET(cfg.cpus[worker], &actual)) {
                affinityFailed = true;
                std::lock_guard<std::mutex> lock(fileMutex);
                std::printf("info string ERROR worker %d affinity verification failed\\n", worker);
                std::fflush(stdout);
                return;
            }
            std::lock_guard<std::mutex> lock(fileMutex);
            std::printf("info string selfplay worker %d cpu %d affinity ok\\n", worker, cfg.cpus[worker]);
            std::fflush(stdout);
        }
#endif'''),
        ('pool.emplace_back(work);','pool.emplace_back(work, i);'),
        ('            const int r = play_one(cfg, mix(cfg.seed * 0x100000001B3ull + uint64_t(g)),',
         '            const uint64_t actualGameSeed = mix(cfg.seed * 0x100000001B3ull + uint64_t(g));\n            const int r = play_one(cfg, actualGameSeed,'),
        ('                std::fwrite(recs.data(), sizeof(TrainRecord), recs.size(), f);', '''                std::fwrite(recs.data(), sizeof(TrainRecord), recs.size(), f);
                if (gameInfo) {
                    std::fprintf(gameInfo, "{\\"game_id\\":%d,\\"game_seed\\":%llu,\\"record_start\\":%llu,\\"records\\":%llu,\\"result_red\\":%d}\\n",
                                 g, (unsigned long long)actualGameSeed, (unsigned long long)writtenRecords,
                                 (unsigned long long)recs.size(), r);
                }
                writtenRecords += recs.size();'''),
        ('    if (policyFile) std::fclose(policyFile);\n    std::printf(',
         '    if (policyFile) std::fclose(policyFile);\n    if (gameInfo) std::fclose(gameInfo);\n    std::printf('),
        ('    std::printf("info string selfplay done %d games, %llu records -> %s\\n",', '''    if (affinityFailed) {
        std::printf("info string ERROR selfplay affinity failed; batch excluded\\n");
        std::fflush(stdout); return;
    }
    std::printf("info string selfplay done %d games, %llu records -> %s\\n",''')]
    for old,new in replacements:
        if source.count(old)!=1:raise ValueError('unexpected ABJ source: '+old[:70])
        source=source.replace(old,new)
    Path(path).write_text(source,encoding='utf-8',newline='\n')

if __name__=='__main__':patch(sys.argv[1])
