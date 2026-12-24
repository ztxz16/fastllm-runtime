// Adapt Data, PagedCacheManager and KvDevice from the engine namespace.
namespace {
    using namespace flrt::kv::tiered;

    class CudaKvMemCache final : public KvMemCache {
        KvMemConfig config;
        int device, pageLen, heads, dim;
        int previousAppendTokens = 0;
        int scoredQueryBucket = -1, scoredQueryInterval = 0;
        bool failed = false;
        DataType computeType, storageType;
        size_t onePageBytes;
        KvMemPages pages;
        PagedCacheManager poolK, poolV;
        Data sums, scoreBuffer, writeSlots, provisionalKeys;
        std::vector<float> scores, logits;
        std::vector<int> appendSlots, viewShape;

        void Publish(Data &keyCache, Data &valueCache) {
            viewShape[1] = pages.Tokens();
            for (Data *cache : {&keyCache, &valueCache}) {
                cache->dataDevice = DataDevice::CUDA;
                cache->dataDeviceIds = {device};
                cache->isPagedKVCache = true;
                cache->pageLen = pageLen;
                cache->pagedKVCacheData = cache == &keyCache ? &poolK : &poolV;
                cache->Resize(viewShape);
                cache->lastPageLen = pages.Tokens() ? (pages.Tokens() - 1) % pageLen + 1 : 0;
                cache->pageIndex.reserve(poolK.maxPages);
                cache->pageIndex.clear();
                for (int p : pages.Visible()) cache->pageIndex.push_back(pages.Slot(p));
            }
        }

        template<class T> void Index(const Data &keys, int oldTokens, int tokens) {
            if (!tokens) return;
            int first = oldTokens / pageLen, last = (oldTokens + tokens - 1) / pageLen;
            IndexKeys<T><<<dim3((heads * dim + 255) / 256, last - first + 1), 256, 0, cudaStreamPerThread>>>(
                (const T*)keys.cudaData, (float*)sums.cudaData, oldTokens, tokens, pageLen, heads * dim, first);
            Check(cudaGetLastError());
        }

        void Allocate(Data &data, DataType dtype, const std::vector<int> &shape) {
            data.dataType = dtype;
            data.UpdateUnitSize();
            data.dataDevice = DataDevice::CUDA;
            data.dataDeviceIds = {device};
            data.Resize(shape);
            data.Allocate();
        }

        template<class T>
        void Run(const Data &rawQ, const Data &rawK, const Data &k, const Data &v,
                 Data &keyCache, Data &valueCache) {
            int oldTokens = pages.Tokens(), tokens = k.dims[1];
            if (tokens <= 0 || tokens > config.prefillTokens || tokens > config.maxTokens - oldTokens) {
                throw std::invalid_argument("KVMem: append exceeds configured context/chunk size");
            }
            int oldPages = (oldTokens + pageLen - 1) / pageLen;
            // A shared prefill selection must not see a later query row. Only
            // query[0] and already committed keys participate in retrieval.
            // Ordinary decode reuses retrieval within a committed query page.
            // Speculative verification uses a configurable committed-token
            // interval. Provisional/rejected rows never advance this interval.
            // A policy change also invalidates the previous query bucket.
            const int queryInterval = pages.InTransaction() ? config.retrievalInterval : pageLen;
            const bool prefillRefresh = !pages.InTransaction() && (tokens > 1 || previousAppendTokens > 1);
            if (oldTokens + tokens > config.residentTokens && oldPages > 0 &&
                (scores.empty() || scoredQueryBucket != oldTokens / queryInterval ||
                 scoredQueryInterval != queryInterval || prefillRefresh)) {
                int qHeads = rawQ.dims[2];
                ScorePages<T><<<dim3(oldPages, qHeads), 256, 0, cudaStreamPerThread>>>(
                    (const T*)rawQ.cudaData, (const float*)sums.cudaData, (float*)scoreBuffer.cudaData,
                    oldPages, oldTokens, pageLen, qHeads, heads, dim);
                Check(cudaGetLastError());
                logits.resize(size_t(qHeads) * oldPages);
                Check(cudaMemcpyAsync(logits.data(), scoreBuffer.cudaData, logits.size() * sizeof(float),
                                      cudaMemcpyDeviceToHost, cudaStreamPerThread));
                Check(cudaStreamSynchronize(cudaStreamPerThread));
                AggregateScores(scores, logits, qHeads, oldPages);
                scoredQueryBucket = oldTokens / queryInterval;
                scoredQueryInterval = queryInterval;
            }
            pages.Append(tokens, scores,
                [&](const std::vector<KvMemPages::ReadPage> &batch) { TransferPages<false>(batch, poolK.cudaData, poolV.cudaData, onePageBytes, cudaStreamPerThread); },
                [&](const std::vector<KvMemPages::WritePage> &batch) { TransferPages<true>(batch, poolK.cudaData, poolV.cudaData, onePageBytes, cudaStreamPerThread); });
            int first = oldTokens / pageLen, last = (oldTokens + tokens - 1) / pageLen;
            appendSlots.clear();
            for (int p = first; p <= last; ++p) appendSlots.push_back(pages.Slot(p));
            Check(cudaMemcpyAsync(writeSlots.cudaData, appendSlots.data(), appendSlots.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, cudaStreamPerThread));
            if (pages.InTransaction()) {
                Check(cudaMemcpyAsync(provisionalKeys.cudaData, rawK.cudaData,
                                      size_t(tokens) * heads * dim * sizeof(T),
                                      cudaMemcpyDeviceToDevice, cudaStreamPerThread));
            } else {
                Index<T>(rawK, oldTokens, tokens);
            }
            auto append = [&](auto *dstK, auto *dstV) {
                AppendKV<<<((size_t)heads * tokens * dim + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    (const T*)k.cudaData, (const T*)v.cudaData, dstK, dstV,
                    (const int*)writeSlots.cudaData, oldTokens, tokens, pageLen, heads, dim);
            };
            if (storageType == FP8_E4M3) {
                append(static_cast<__nv_fp8_e4m3 *>(poolK.cudaData), static_cast<__nv_fp8_e4m3 *>(poolV.cudaData));
            } else {
                append(static_cast<T *>(poolK.cudaData), static_cast<T *>(poolV.cudaData));
            }
            Check(cudaGetLastError());
            // The pageable host metadata must remain valid until its copy ends.
            Check(cudaStreamSynchronize(cudaStreamPerThread));
            previousAppendTokens = tokens;
            Publish(keyCache, valueCache);
        }

    public:
        CudaKvMemCache(const KvMemConfig &config, const Data &k, DataType cacheType, int queryHeads)
            : config(config), device(KvDevice::current()), pageLen(GetPageLen()),
              heads(k.dims[0]), dim(k.dims[2]), computeType(k.dataType), storageType(cacheType),
              onePageBytes(GetDataBytes(storageType, pageLen, size_t(heads) * dim)), pages(config, pageLen, onePageBytes * 2) {
            const int maxPages = (config.maxTokens + pageLen - 1) / pageLen;
            const int resident = std::min(maxPages, config.residentTokens / pageLen);
            viewShape = {heads, 0, dim};
            if (maxPages > resident) {
                Allocate(scoreBuffer, DataType::FLOAT32, {queryHeads, maxPages});
                scores.reserve(maxPages);
                logits.reserve(size_t(queryHeads) * maxPages);
            }
            // Transactional verification stores only the raw rows needed by
            // FinishTransaction. Do not grow or discard a tensor each round.
            Allocate(provisionalKeys, computeType, {std::min(config.maxTokens, config.prefillTokens), heads, dim});
            for (auto *pool : {&poolK, &poolV}) {
                pool->type = PagedCacheManager::PAGED_CACHE_MANAGER_TYPE_KV_CACHE;
                pool->pageLen = pageLen;
                pool->maxPages = resident;
                Allocate(*pool, storageType, {pool->maxPages, pageLen, heads, dim});
            }
            const int maxAppendPages = std::min(config.prefillTokens / pageLen + 1,
                                                (config.maxTokens + pageLen - 1) / pageLen);
            appendSlots.reserve(maxAppendPages);
            Allocate(writeSlots, DataType::INT32, {maxAppendPages});
            Allocate(sums, DataType::FLOAT32, {maxPages, heads, dim});
            Check(cudaMemsetAsync(sums.cudaData, 0, sums.GetBytes(), cudaStreamPerThread));
        }
        ~CudaKvMemCache() override {
            int previous = KvDevice::current();
            KvDevice::select(device);
            cudaStreamSynchronize(cudaStreamPerThread);
            KvDevice::select(previous);
        }
        const KvMemStats& Stats() const override { return pages.Stats(); }
        void BeginTransaction(int tokens) override {
            if (failed || KvDevice::current() != device) {
                throw std::runtime_error("KVMem: transaction on an unusable cache or wrong device");
            }
            pages.BeginTransaction(tokens);
        }
        void FinishTransaction(int acceptedTokens, Data &keyCache, Data &valueCache) override {
            if (failed || KvDevice::current() != device ||
                keyCache.kvMemCache.get() != this || valueCache.kvMemCache.get() != this) {
                throw std::runtime_error("KVMem: invalid transaction owner/device or failed cache");
            }
            // Validate the prefix before launching an irreversible index update.
            pages.FinishTransaction(acceptedTokens);
            try {
                const int committedBase = pages.Tokens() - acceptedTokens;
                if (computeType == DataType::FLOAT16) {
                    Index<half>(provisionalKeys, committedBase, acceptedTokens);
                } else {
                    Index<__nv_bfloat16>(provisionalKeys, committedBase, acceptedTokens);
                }
                Check(cudaStreamSynchronize(cudaStreamPerThread));
                // A fully cancelled round must not retain a selection derived
                // from its uncommitted first query. Partial commits keep row 0.
                if (!acceptedTokens) {
                    scores.clear();
                    scoredQueryBucket = -1;
                    scoredQueryInterval = 0;
                }
                previousAppendTokens = 0;
                Publish(keyCache, valueCache);
            } catch (...) {
                failed = true;
                throw;
            }
        }
        void Append(const Data &rawQ, const Data &rawK, const Data &k, const Data &v,
                    Data &keyCache, Data &valueCache) override {
            if (KvDevice::current() != device || k.dataType != computeType || v.dataType != computeType ||
                rawQ.dataType != computeType || rawK.dataType != computeType || keyCache.dataType != storageType || valueCache.dataType != storageType ||
                k.dims.size() != 3 || k.dims != v.dims || k.dims[0] != heads || k.dims[2] != dim ||
                rawK.dims.size() != 4 || rawK.dims[0] != 1 || rawK.dims[1] != k.dims[1] ||
                rawK.dims[2] != heads || rawK.dims[3] != dim || rawQ.dims.size() != 4 ||
                rawQ.dims[0] != 1 || rawQ.dims[1] != k.dims[1] || rawQ.dims[2] <= 0 ||
                rawQ.dims[2] % heads != 0 || rawQ.dims[3] != dim ||
                (!scoreBuffer.dims.empty() && rawQ.dims[2] > scoreBuffer.dims[0])) {
                throw std::invalid_argument("KVMem: unsupported device, dtype or Q/K/V shape");
            }
            for (const Data *data : {&rawQ, &rawK, &k, &v}) {
                if (data->dataDevice != DataDevice::CUDA || !data->cudaData || data->multiDeviceData) {
                    throw std::invalid_argument("KVMem: Q/K/V must be contiguous single-device CUDA tensors");
                }
            }
            if (failed) throw std::runtime_error("KVMem: cache unusable after a failed CUDA append");
            try {
                if (computeType == DataType::FLOAT16) Run<half>(rawQ, rawK, k, v, keyCache, valueCache);
                else if (computeType == DataType::BFLOAT16) Run<__nv_bfloat16>(rawQ, rawK, k, v, keyCache, valueCache);
                else throw std::invalid_argument("KVMem: only FP16/BF16 query activations are supported");
            } catch (...) {
                failed = true;
                throw;
            }
        }
    };
}

void KvMemAppend(const Data &rawQ, const Data &rawK, const Data &k, const Data &v,
                 Data &keyCache, Data &valueCache) {
    if (!keyCache.kvMemConfig || !keyCache.kvMemConfig->enabled || k.dims.size() != 3) {
        throw std::invalid_argument("KVMem: cache is not configured");
    }
    if (keyCache.kvMemCache != valueCache.kvMemCache) {
        throw std::invalid_argument("KVMem: key/value cache owners differ");
    }
    if (!keyCache.kvMemCache) {
        if (!keyCache.pageIndex.empty() || !valueCache.pageIndex.empty()) {
            throw std::invalid_argument("KVMem: cannot attach to an existing KV cache");
        }
        if (keyCache.dataType != valueCache.dataType || v.dataType != k.dataType ||
            rawK.dataType != k.dataType || rawQ.dataType != k.dataType ||
            (k.dataType != FLOAT16 && k.dataType != BFLOAT16) ||
            (keyCache.dataType != k.dataType && keyCache.dataType != FP8_E4M3)) {
            throw std::invalid_argument("KVMem: unsupported activation and KV storage types");
        }
        if (k.dims[0] <= 0 || k.dims[2] <= 0 || rawQ.dims.size() != 4 ||
            rawQ.dims[2] <= 0 || rawQ.dims[2] % k.dims[0] != 0)
            throw std::invalid_argument("KVMem: invalid head geometry");
        auto owner = std::make_shared<CudaKvMemCache>(*keyCache.kvMemConfig, k, keyCache.dataType, rawQ.dims[2]);
        keyCache.kvMemCache = valueCache.kvMemCache = owner;
    }
    keyCache.kvMemCache->Append(rawQ, rawK, k, v, keyCache, valueCache);
}
