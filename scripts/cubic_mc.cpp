// Periodic simple-cubic two-harmonic XY model. K=-1, J=4 cos(t0), T in |K| units.
// Usage: cubic_mc L t0_deg T burn sweeps seed start(0=random,1=canted,2=annealed random) [snapshot_csv|-] [pair_csv]
// pair_csv: distribution of the angle between spins on opposite sublattices at the largest
// separation, displacement (L/2, L/2, L/2 or L/2-1). Eight lines block,c1,c2,c3 with
// c_p = <cos p(theta_i - theta_j)>, then one line of 180 one-degree counts of |theta_i - theta_j|.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr double pi = 3.14159265358979323846;
struct Spin { double x, y; };
Spin rotate(Spin a, Spin b) { return {a.x*b.x-a.y*b.y, a.x*b.y+a.y*b.x}; }
Spin direction(double a) { return {std::cos(a), std::sin(a)}; }
double dot(Spin a, Spin b) { return a.x*b.x+a.y*b.y; }
Spin reflect(Spin a, Spin axis) {
    double twice = 2*dot(a, axis);
    return {twice*axis.x-a.x, twice*axis.y-a.y};
}
struct Site { Spin s, q; };
Site site(Spin s) {
    double norm = std::sqrt(dot(s,s));
    s = {s.x/norm,s.y/norm};
    return {s,rotate(s,s)};
}

class Cubic {
    int L, volume;
    double J, temp;
    std::mt19937_64 rng;
    std::vector<Site> spins;
    std::vector<std::array<int,6>> nbr;
    std::vector<int> parity, visited, cluster;
    int mark = 0;

    double uniform() { return std::generate_canonical<double,53>(rng); }
    int pick(int n) { return static_cast<int>(uniform()*n); }
    int index(int x,int y,int z) const { return (z*L+y)*L+x; }
    double bond(const Site& a,const Site& b) const { return -J*dot(a.s,b.s)+dot(a.q,b.q); }
    bool accept(double cost) { return cost<=0 || uniform()<std::exp(-cost/temp); }
public:
    Cubic(int size,double t0,double temperature,uint64_t seed,bool cold):
        L(size),volume(L*L*L),J(4*std::cos(t0)),temp(temperature),rng(seed),
        spins(volume),nbr(volume),parity(volume),visited(volume) {
        for (int z=0;z<L;++z) for (int y=0;y<L;++y) for (int x=0;x<L;++x) {
            int i=index(x,y,z);
            parity[i]=((x+y+z)%2==0)?1:-1;
            spins[i]=site(direction(cold ? (parity[i]==1?0:t0) : 2*pi*uniform()));
            nbr[i]={index((x+1)%L,y,z),index((x+L-1)%L,y,z),index(x,(y+1)%L,z),
                    index(x,(y+L-1)%L,z),index(x,y,(z+1)%L),index(x,y,(z+L-1)%L)};
        }
        cluster.reserve(volume);
    }
    void sweep() {
        // A neighbor-axis reflection is an involution conditional on the other spins.
        // The symmetric rotations and uniform proposals also obey Metropolis balance.
        for(int i=0;i<volume;++i) {
            Spin trial;
            double choice=uniform();
            if(choice<0.35) trial=reflect(spins[i].s,spins[nbr[i][pick(6)]].s);
            else if(choice<0.55) trial=direction(2*pi*uniform());
            else trial=rotate(spins[i].s,direction((2*uniform()-1)*std::min(pi,std::sqrt(temp))));
            Site next=site(trial);
            Site diff={{next.s.x-spins[i].s.x,next.s.y-spins[i].s.y},
                       {next.q.x-spins[i].q.x,next.q.y-spins[i].q.y}};
            double delta=0;
            for(int j:nbr[i]) delta+=bond(diff,spins[j]);
            if(accept(delta)) spins[i]=next;
        }
        // Reflection leaves all internal bonds invariant. Link probability depends on
        // the energy cost of reflecting only the growing end of a boundary bond.
        Spin axis=uniform()<0.5 ? spins[pick(volume)].s : direction(pi*uniform());
        ++mark;
        cluster.clear();
        int seed=pick(volume);
        cluster.push_back(seed);
        visited[seed]=mark;
        for(size_t head=0;head<cluster.size();++head) {
            int i=cluster[head];
            Site next=site(reflect(spins[i].s,axis));
            for(int j:nbr[i]) {
                if(visited[j]==mark) continue;
                double cost=bond(next,spins[j])-bond(spins[i],spins[j]);
                if(!accept(cost)) {
                    cluster.push_back(j);
                    visited[j]=mark;
                }
            }
            spins[i]=next;
        }
    }
    // Offer a whole-box twist to help a periodic sample escape a wound configuration.
    // Opposite twists have identical proposal probability. Measure the seam bonds too.
    void twist() {
        int axis=pick(3);
        int pitch=1+pick(3);
        double angle=(pick(2)?1:-1)*2*pi/(L*pitch);
        std::vector<Spin> rotations(L);
        for(int k=0;k<L;++k) rotations[k]=direction(k*angle);
        auto next=spins;
        for(int i=0;i<volume;++i) {
            int coordinate=i/(axis==0?1:(axis==1?L:L*L))%L;
            next[i]=site(rotate(spins[i].s,rotations[coordinate]));
        }
        double cost=0;
        for(int i=0;i<volume;++i) {
            int j=nbr[i][2*axis];
            cost+=bond(next[i],next[j])-bond(spins[i],spins[j]);
        }
        if(accept(cost)) spins.swap(next);
    }
    void anneal(int steps) {
        const double target=temp;
        const double initial=std::max(target,5.0);
        for(int n=0;n<steps;++n) {
            temp=initial*std::pow(target/initial,double(n+1)/steps);
            sweep();
            if(n%8==7) twist();
        }
        temp=target;
    }
    // Emit spins in (z,y,x) index order for optional spatial Fourier diagnostics.
    void snapshot(std::ostream& stream) const {
        for (const auto& spin : spins) stream << spin.s.x << ',' << spin.s.y << '\n';
    }
    // Far opposite-sublattice pairs: adds cos(p dtheta), p=1..3, and one-degree counts of |dtheta|.
    void pairs(std::array<double,3>& c, std::vector<double>& hist) const {
        int h=L/2, dz=(3*h)%2 ? h : h-1;
        for(int z=0;z<L;++z) for(int y=0;y<L;++y) for(int x=0;x<L;++x) {
            const Site& a=spins[index(x,y,z)];
            const Site& b=spins[index((x+h)%L,(y+h)%L,(z+dz)%L)];
            double co=dot(a.s,b.s), si=a.s.x*b.s.y-a.s.y*b.s.x;
            c[0]+=co; c[1]+=dot(a.q,b.q); c[2]+=dot(rotate(a.s,a.q),rotate(b.s,b.q));
            int bin=static_cast<int>(std::fabs(std::atan2(si,co))*180/pi);
            hist[std::min(bin,179)]+=1;
        }
    }
    int sites() const { return volume; }
    // Per-site energy, second and fourth moments of the three intensive order parameters.
    std::array<double,7> measure() const {
        std::array<Spin,3> sums{};
        double energy=0;
        for(int i=0;i<volume;++i) {
            auto a=spins[i];
            std::array<Spin,3> obs={a.s,a.q,rotate(a.s,a.q)};
            for(int p=0;p<3;++p) {
                int sign=(p==0)?1:parity[i];
                sums[p].x+=sign*obs[p].x;
                sums[p].y+=sign*obs[p].y;
            }
            for(int k:{0,2,4}) energy+=bond(a,spins[nbr[i][k]]);
        }
        std::array<double,7> result{energy/volume};
        for(int p=0;p<3;++p) {
            double sq=dot(sums[p],sums[p])/(double(volume)*volume);
            result[1+2*p]=sq;
            result[2+2*p]=sq*sq;
        }
        return result;
    }
};

int main(int argc,char** argv) {
    if(argc<8 || argc>10) return 2;
    int l=std::stoi(argv[1]), burn=std::stoi(argv[4]), sweeps=std::stoi(argv[5]);
    double angle=std::stod(argv[2]), temp=std::stod(argv[3]);
    int cold=std::stoi(argv[7]);
    if(l<4 || l%2 || l>128 || temp<=0 || burn<0 || sweeps<=0 || sweeps%32 || (cold<0 || cold>2)) return 2;
    Cubic system(l,angle*pi/180,temp,std::stoull(argv[6]),cold==1);
    std::ofstream snapshots;
    bool snap=argc>=9 && std::string(argv[8])!="-";
    std::ofstream pairfile;
    std::vector<double> hist(180,0.0);
    if(argc==10) {
        pairfile.open(argv[9]);
        if(!pairfile) return 2;
        pairfile << std::setprecision(12);
    }
    if(snap) {
        snapshots.open(argv[8]);
        if(!snapshots) return 2;
        snapshots << std::setprecision(15);
    }
    if(cold==2) system.anneal(burn);
    for(int n=0;n<burn;++n) { system.sweep(); if(n%8==7) system.twist(); }
    std::cout<<std::setprecision(12);
    for(int block=0;block<8;++block) {
        std::array<double,7> sums{};
        std::array<double,3> far{};
        int samples=0;
        for(int n=0;n<sweeps/8;++n) {
            system.sweep();
            if(n%8==7) system.twist();
            if(n%4==3) {
                auto obs=system.measure();
                for(size_t i=0;i<sums.size();++i) sums[i]+=obs[i];
                if(argc==10) system.pairs(far,hist);
                ++samples;
            }
        }
        std::cout<<block;
        for(double value:sums) std::cout<<","<<value/samples;
        std::cout<<"\n";
        if(snap) system.snapshot(snapshots);
        if(argc==10) {
            double norm=double(samples)*system.sites();
            pairfile<<block<<","<<far[0]/norm<<","<<far[1]/norm<<","<<far[2]/norm<<"\n";
        }
    }
    if(argc==10) {
        for(size_t k=0;k<hist.size();++k) pairfile<<(k?",":"")<<hist[k];
        pairfile<<"\n";
    }
}
