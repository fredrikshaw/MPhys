# Optional independent cross-check with the pinned external gf_radial.
# Keep all intermediate wavefunctions in a fresh temporary directory.
using LinearAlgebra, SHA
BLAS.set_num_threads(1)
const upstream=abspath(ARGS[1],"src")
const rows=readlines(ARGS[2])[2:end]
const output=abspath(ARGS[3])
const ncheck=length(ARGS)>3 ? parse(Int,ARGS[4]) : typemax(Int)
const src=mktempdir()
for f in ("solve_sr_rates.jl","heunc.jl","state_utils.jl","Core/constants.jl")
    data=read(joinpath(upstream,f),String)
    if f=="solve_sr_rates.jl"
        @assert bytes2hex(sha256(data))=="dce07ed1ff81c7f21ea6d06312589b4a92999412499e41d7e91e9914d6738e7a"
    elseif f=="heunc.jl"
        data=replace(data,"using DifferentialEquations"=>"using OrdinaryDiffEq")
    end
    dest=joinpath(src,f)
    mkpath(dirname(dest))
    write(dest,data)
end

# Initialise ForwardDiff's BigFloat residuals before calling the in-place
# wrapper. Otherwise this environment can silently take the NR fallback.
function initialized_solve(f,input;autodiff=:forward,kwargs...)
    function evaluate(x)
        out=zero.(x)
        f(out,x)
        out
    end
    function derivative!(result,x)
        result .= jacobian(evaluate,x)
        result
    end
    nlsolve(f,derivative!,input;kwargs...)
end
let file=joinpath(src,"solve_sr_rates.jl")
    s=read(file,String)
    firstline=findfirst("function find_im_part(",s).start
    lastline=findnext("\nend\n",s,firstline).stop
    patched=replace(s[firstline:lastline],"nlsolve(wrapper!"=>"initialized_solve(wrapper!")
    write(file,s[1:prevind(s,firstline)]*patched*s[nextind(s,lastline):end])
end
include(joinpath(src,"solve_sr_rates.jl"))
include(joinpath(src,"Core/constants.jl"))
GF_CACHE_DIR[]=joinpath(src,"cache")

function testpoint(channel,alpha,spin)
    s=split(channel,"_")
    l1,l2,l3=[parse_state_from_args(String(s[i])) for i in 1:3]
    n=maximum(first.((l1,l2,l3)))
    h=0.2*(alpha/.03)^2/(n*(2n+1)/21)
    gf_radial(alpha/GNew,1.,spin,l1...,l2...,l3...;
        rpts=1500,Npts_Bnd=2000,eps_fac=1e-3,Ntot_safe=30000,Nang=5000000,
        NON_REL=false,h_mve=h,to_inf=true,rmaxT=100,run_leaver=true,
        NptsCh=70,cvg_acc=1e-20,prec=200,iterC=10,debug=true,
        der_acc=1e-20,Lcheb=4,use_heunc=true,BHlmax=2,ang_method=:gl)
end

function check()
    count=0
    open(output,"w") do io
        println(io,"channel,alpha,spin,expected,rate,relative_difference")
        for line in rows
            ch,x,a,_,_,ref=split(line,',')
            ref=="NaN" && continue
            value=Float64(testpoint(ch,parse(Float64,x),parse(Float64,a)))
            err=value/parse(Float64,ref)-1
            println(io,join((ch,x,a,ref,value,err),','))
            flush(io)
            @assert abs(err)<1e-5
            count+=1
            count>=ncheck && break
        end
    end
    @assert count==min(64,ncheck)
    @assert !isfile("nr_fallback_log.txt")
end
cd(check,src)
