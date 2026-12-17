include("escape.jl")

const header = "spin,alpha,channel,rate,stationary_rate,outer_rate,refined_rate,gap,width_binding,radial_ok,status"
function cell(a,x,b,p)
    i,j,k=Processes[p]
    levels=(b[i],b[j],b[k])
    width=maximum(z->abs(imag(z.w))/(x-real(z.w)),levels)
    radial=all(z->z.peaks==z.n-z.m,levels)
    v,gap,_=scattering(levels...,x,a)
    if gap<=0
        st=outer=refined=0.
        status="closed"
    else
        st=scattering(levels...,x,a;stationary=true)[1]
        outer=scattering(levels...,x,a;outer=1.25)[1]
        refined=scattering(levels...,x,a;refine=2,pts=3000)[1]
        @assert isfinite(st) && st>0
        if !isfinite(v) || !(v>0)
            status="wkb_unavailable"
        elseif !radial || width>=0.1
            status="broad_or_distorted"
        elseif any(r->!isfinite(r) || abs(r/v-1)>0.1,(outer,refined,st))
            status="sensitive"
        else
            status="stable"
        end
    end
    (a,x,Names[p],v,st,outer,refined,gap,width,Int(radial),status)
end

function sweep(modefile,output)
    M=readdlm(modefile,',',Float64,skipstart=1)
    @assert size(M)==(48000,9)
    slices=Vector{String}(undef,100)
    Threads.@threads :dynamic for spinid in 1:100
        a=(spinid-1)/100
        buf=IOBuffer()
        for ia=1:120
            x=ia/100
            offset=((spinid-1)*120+ia-1)*4
            b=map(1:4) do t
                row=@view M[offset+t,:]
                n,l=Modes[t]
                @assert row[1:4]==[a,x,n,l]
                bound(n,l,complex(row[5],row[6]),x,a)
            end
            for p in 1:4
                r=cell(a,x,b,p)
                println(buf,join(r,','))
            end
        end
        slices[spinid]=String(take!(buf))
        println("complete spin ",a)
        flush(stdout)
    end
    open(output,"w") do io
        println(io,header)
        for s in slices
            write(io,s)
        end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    sweep(ARGS[1],ARGS[2])
end
