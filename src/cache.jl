# On-disk cache for raw API responses, plus polite rate limiting.
#
# Responses are stored verbatim so a source's parsing can change without
# re-fetching. Location defaults to `<repo>/data/cache` and can be overridden
# with the DIOMEDES_CACHE environment variable.

default_cache_dir() = get(ENV, "DIOMEDES_CACHE", joinpath(dirname(@__DIR__), "data", "cache"))

"""
    RateLimiter(min_interval; per_hour = 0)

Ensures at least `min_interval` seconds between successive requests and, with
`per_hour > 0`, at most `per_hour` requests in any rolling hour: when the hour's
budget is spent, `wait!` sleeps until the oldest request in it ages out (#166:
Jolpica allows 4 req/s in bursts but only 500 req/hour, and a cold fetch of the
full history is thousands of requests).
"""
mutable struct RateLimiter
    min_interval::Float64
    last::Float64
    per_hour::Int
    recent::Vector{Float64}     # times of the requests in the last hour (with per_hour > 0)
end
RateLimiter(min_interval::Real; per_hour::Integer = 0) = RateLimiter(Float64(min_interval), 0.0, Int(per_hour), Float64[])

# `now` and `nap` are the clock and sleep, replaceable in tests
function wait!(rl::RateLimiter; now = time, nap = sleep)
    t = now()
    if rl.per_hour > 0
        filter!(x -> x > t - 3600, rl.recent)
        if length(rl.recent) >= rl.per_hour
            d = first(rl.recent) + 3600 - t
            @info "Rate limit: $(rl.per_hour) requests in the last hour; waiting $(round(d / 60; digits = 1)) min"
            nap(d)
            t = now()
            filter!(x -> x > t - 3600, rl.recent)
        end
    end
    dt = t - rl.last
    if dt < rl.min_interval
        nap(rl.min_interval - dt)
        t = now()
    end
    rl.last = t
    rl.per_hour > 0 && push!(rl.recent, t)
    return nothing
end

# SHA-1 rather than `hash`, which is not stable across Julia versions.
cache_path(cache_dir, key) = joinpath(cache_dir, bytes2hex(sha1(key)) * ".json")

"""
    cached_get(url; cache_dir, limiter, refresh=false, max_retries=5, max_wait=3700)

GET `url` and return the body as a `String`, reading from / writing to the cache.
On HTTP 5xx it backs off exponentially, up to `max_retries` attempts. On HTTP 429
(rate limited) it keeps waiting, honouring `Retry-After` if given, until it has
waited `max_wait` seconds in all (an hourly limit can take most of an hour to
clear, #166), then gives up.
"""
function cached_get(
        url::AbstractString; cache_dir::AbstractString = default_cache_dir(),
        limiter::RateLimiter, refresh::Bool = false, max_retries::Int = 5, max_wait::Real = 3700,
        get = (u; kw...) -> HTTP.get(u; kw...), nap = sleep
    )
    path = cache_path(cache_dir, url)
    if !refresh && isfile(path)
        return read(path, String)
    end
    backoff, waited, errors = 2.0, 0.0, 0
    while true
        wait!(limiter; nap)
        resp = get(url; status_exception = false, read_idle_timeout = 60, headers = ["User-Agent" => "Diomedes.jl"])
        if resp.status == 200
            body = String(resp.body)
            mkpath(cache_dir)
            write(path, body)
            return body
        elseif resp.status == 429 || resp.status >= 500
            resp.status >= 500 && (errors += 1)
            (errors >= max_retries || waited >= max_wait) &&
                error("giving up on $url: HTTP $(resp.status) after $(round(waited; digits = 0)) s of retries")
            ra = HTTP.header(resp, "Retry-After", "")
            delay = min(max(something(tryparse(Float64, ra), 0.0), backoff), max(max_wait - waited, 1.0))   # Retry-After can be 0
            @warn "HTTP $(resp.status) from $url; retrying in $(delay)s"
            nap(delay)
            waited += delay
            backoff = min(2backoff, 300.0)
        else
            error("HTTP $(resp.status) fetching $url")
        end
    end
    return
end

cached_json(url; kw...) = JSON3.read(cached_get(url; kw...))
