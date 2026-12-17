include("escape.jl")

# Independently resolve 40 (alpha,spin) pairs with a deeper continued fraction
# and a denser representation of the bound states.
function converge(modefile,output)
    M=readdlm(modefile,',',Float64,skipstart=1)
    open(output,"w") do fh
        println(fh,"spin,alpha,channel,max_delta_omega,rate,dense_rate,relative_difference")
        for sa in (0,50,69,95,99), ia in (1,10,32,38,45,60,90,120)
            x=ia/100; a=sa/100
            err=0.
            original=Bound[]; dense=Bound[]
            for (t,(n,l)) in enumerate(Modes)
                row=M[(sa*120+ia-1)*4+t,:]
                nu=complex(row[5],row[6])
                nu2,res=root(nu,x,a,n,l,60000)
                @assert res<2e-8 && abs(nu2-nu)<1e-3
                push!(original,bound(n,l,nu,x,a))
                push!(dense,bound(n,l,nu2,x,a;pts=4000,terms=6000,depth=60000))
                err=max(err,abs(original[end].w-dense[end].w))
            end
            for (p,(i,j,k)) in enumerate(Processes)
                r=scattering(original[i],original[j],original[k],x,a)[1]
                q=scattering(dense[i],dense[j],dense[k],x,a)[1]
                println(fh,join((a,x,Names[p],err,r,q,r==0 ? NaN : q/r-1),','))
            end
        end
    end
end
converge(ARGS...)
