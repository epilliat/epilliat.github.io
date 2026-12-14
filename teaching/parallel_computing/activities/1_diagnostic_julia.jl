# Diagnose before optimizing (Julia)  20 min.
# Time the three stages of a pipeline, then speed up one. Fill the blank, run each #%% cell.

#%% setup
using Statistics
raw = collect(1:200_000)

function transform(x)
    y = []
    for v in x
        push!(y, v^2)
    end
    return y
end

function pipeline(transform, raw)
    t0 = time_ns(); x = Float64.(raw)      # prepare
    t1 = time_ns(); y = transform(x)       # transform
    t2 = time_ns(); result = sum(y)        # summarize
    t3 = time_ns()
    return result, [t1 - t0, t2 - t1, t3 - t2] ./ 1e9
end

stage_medians(f) = (pipeline(f, raw); [median(pipeline(f, raw)[2][k] for _ in 1:5) for k in 1:3])

#%% One run: the result, then the three stage times (s)
pipeline(transform, raw)

#%% Median of 5 runs per stage (s): prepare, transform, summarize
before = stage_medians(transform)

#%% What does transform return?
transform([1.0, 2.0, 3.0])

#%% Your turn: the same squares, faster
function faster_transform(x)
    #= SOLUTION: return the squares of x in a vector whose element type is known =#
    y = Float64[]
    for v in x
        push!(y, v^2)
    end
    return y
    #= END =#
end

#%% Check, then before and after
@assert pipeline(faster_transform, raw)[1] ≈ pipeline(transform, raw)[1]
after = stage_medians(faster_transform)
f, s = before[2] / sum(before), before[2] / after[2]
println("local speedup ", round(s, digits=1), "   model 1/((1-f)+f/s) ", round(1 / ((1 - f) + f / s), digits=2),
        "   observed ", round(sum(before) / sum(after), digits=2))
