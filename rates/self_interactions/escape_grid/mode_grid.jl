include("modes.jl")
BLAS.set_num_threads(1)
function writegrid(file, spins; depth=30000)
    slices=Vector{String}(undef,length(spins))
    Threads.@threads :dynamic for j in eachindex(spins)
        spin=spins[j]
        modes=[track(spin,n,l;depth=depth) for (n,l) in Modes]
        buf=IOBuffer()
        for i in 1:120
            for (idx,(n,l)) in enumerate(Modes)
                nu,err=modes[idx][i]
                _,omega,q=recurrence(nu,i/100,spin,l)
                @assert 0<real(omega)<i/100 && real(q)<0
                println(buf,join((spin,i/100,n,l,real(nu),imag(nu),real(omega),imag(omega),err),','))
            end
        end
        slices[j]=String(take!(buf))
        if j%10==0
            println("modes spin ",spin)
            flush(stdout)
        end
    end
    open(file,"w") do io
        println(io,"spin,alpha,n,l,nu_re,nu_im,omega_re,omega_im,residual")
        for s in slices;write(io,s);end
    end
end
if abspath(PROGRAM_FILE)==@__FILE__
    writegrid(ARGS[1],collect(0:99)./100)
end
