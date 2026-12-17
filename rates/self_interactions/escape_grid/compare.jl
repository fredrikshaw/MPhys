include("escape.jl")
# Evaluate archive nodes directly. Only the starting estimate of nu uses
# neighbouring grid cells. No tabulated amplitudes enter the solver.
function compare(modefile,references,output)
    M=readdlm(modefile,',',Float64,skipstart=1)
    @assert size(M)==(48000,9)
    cache=Dict{Tuple{Float64,Float64},Vector{Bound}}()
    open(output,"w") do io
        println(io,"channel,alpha,spin,archive,archive_rate,direct_rate,computed_rate,relative_archive,relative_direct")
        for line in readlines(references)[2:end]
            ch,xs,as,archive,tab,direct=split(line,',')
            x,a=parse.(Float64,(xs,as))
            b=get!(cache,(x,a)) do
                ia=clamp(floor(Int,100x),1,119)
                start=(120*round(Int,100a)+ia-1)*4
                map(1:4) do t
                    n,l=Modes[t]
                    getnu(idx)=complex(M[idx,5],M[idx,6])
                    guess=getnu(start+t)+(100x-ia)*(getnu(start+t+4)-getnu(start+t))
                    nu,r=root(guess,x,a,n,l,30000)
                    @assert abs(nu-guess)<0.005 && r<2e-8
                    bound(n,l,nu,x,a)
                end
            end
            i,j,k=Processes[findfirst(==(ch),Names)]
            value=scattering(b[i],b[j],b[k],x,a)[1]
            diff_archive=value/parse(Float64,tab)-1
            diff_direct=value/parse(Float64,direct)-1
            println(io,join((line,value,diff_archive,diff_direct),','))
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    compare(ARGS...)
end
