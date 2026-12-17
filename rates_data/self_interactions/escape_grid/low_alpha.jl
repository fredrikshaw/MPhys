include(joinpath(ARGS[1],"sweep.jl"))
open(ARGS[2],"w") do fd
    println(fd,header)
    for ia=0:99
        a=ia/100
        x=.007
        bs=map(Modes) do (n,l)
            guess=complex(n-6/(2l+1)*x^2+2a*x^3/((l+.5)*(l+1)))
            nu,err=root(guess,x,a,n,l,30000)
            @assert err<2e-8 && abs(nu-n)<.01
            bound(n,l,nu,x,a)
        end
        for p in 1:4
            println(fd, join(cell(a,x,bs,p),','))
        end
    end
end
