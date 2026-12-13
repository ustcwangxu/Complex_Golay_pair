#include <iostream>
#include <vector>
#include <cmath>
#include <complex>
#include <ctime>
#include <bitset>
#include <cstdint>
#include <queue>
#include <fstream>  
#include <sstream>  
#include <string> 
#include <omp.h>
#include <chrono>
#include <ctime>
#include <iomanip>
//#include <intrin.h>
#include <bit>
#include <array>
#include <atomic>
using namespace std;


const int n = 3;
const int l = 2;

std::atomic<long long> cntxpypeq{ 0 };
long long cntpre = 0;
std::atomic<long long> cnt2{ 0 };
std::atomic<long long> cnt1{ 0 };
std::atomic<long long> cnt{ 0 };
//std::atomic<long long> cntP{ 0 };
std::atomic<long long> cnteq{ 0 };
std::atomic<long long> cntgood{ 0 };
std::atomic<int> rank_r[2 * n];


const uint64_t my0 = pow(2, ((n + 1) / 2)) - 1;
const uint64_t my1 = pow(2, ((n + 1) / 2 - 1)) - 1;
const uint64_t my2 = pow(2, ((n + 1) / 2 - 2)) - 1;

const uint64_t mqx = pow(2, n - 2) - 1;
const uint64_t mqy = pow(2, n - 1) - 1;
const uint64_t m = pow(2, n) - 1;
const uint64_t mr = pow(2, 2 * n) - 1;
const uint64_t m2 = pow(2, 2 * n - 4) - 1;
const uint64_t m3 = pow(2, n - 2) - 1;
const uint64_t m1 = 1;

struct XPRecord {
    std::uint64_t XP;
    int revpos;
    bool revx;
    bool revnx;
};
std::vector<XPRecord> A;


/*
uint32_t reverseBits(uint32_t n) {
    n = (n >> 1 & 0x55555555) | (n << 1 & 0xAAAAAAAA);
    n = (n >> 2 & 0x33333333) | (n << 2 & 0xCCCCCCCC);
    n = (n >> 4 & 0x0F0F0F0F) | (n << 4 & 0xF0F0F0F0);
    n = (n >> 8 & 0x00FF00FF) | (n << 8 & 0xFF00FF00);
    return (n >> 16) | (n << 16);
}
*/
uint32_t reverseBits(uint32_t num) {
    // 先翻转32位
    num = ((num & 0x55555555) << 1) | ((num & 0xAAAAAAAA) >> 1);
    num = ((num & 0x33333333) << 2) | ((num & 0xCCCCCCCC) >> 2);
    num = ((num & 0x0F0F0F0F) << 4) | ((num & 0xF0F0F0F0) >> 4);
    num = ((num & 0x00FF00FF) << 8) | ((num & 0xFF00FF00) >> 8);
    // num = ((num & 0x0000FFFF) << 16) | ((num & 0xFFFF0000) >> 16);
    num >>= (16 - ((n - 1) / 2));
    return num;
}

void generateSubmasks(uint64_t R) {
    // 这种位运算技巧可以从 R 开始递减遍历所有子掩码
    // 当 submask 减为 0 后，由于 (0 - 1) & R 会重新回到 R，所以用它作为结束条件
    uint64_t submask = R;

    std::cout << "生成的数如下 (共计 2^k 个):" << std::endl;

    // 特殊处理 R = 0 的情况
    if (R == 0) {
        std::cout << std::bitset<64>(0) << " (" << 0 << ")" << std::endl;
        return;
    }

    do {
        // 打印二进制表示（以 64 位为例）和十进制数值
        std::cout << std::bitset<64>(submask) << " (" << submask << ")" << std::endl;

        // 核心算法：求下一个子掩码
        // 这个操作会将 submask 中属于 R 的 1 位按二进制减法逻辑递减
        submask = (submask - 1) & R;

    } while (submask != R); // 当循环一圈回到 R 时停止
}


void Solve(uint32_t& XP, uint32_t& YP, int& rank, uint64_t(&Q)[2 * n - 1], uint64_t& R, uint32_t(&P)[n][2], uint32_t(&nP)[n][2], int(&PSr)[n], int(&PSi)[n]) {
    int f = 2 * n - 3 - rank;
    int c = 0;
    int cntR1 = 0;
    int T[n] = { 0 };
    uint64_t q, mask;
    /*
    std::cout << "XP=: " << std::bitset<n>(XP) << std::endl;
    std::cout << "YP=: " << std::bitset<n>(YP) << std::endl;
    std::cout << "rank=: " << rank<<"f=: "<< f << std::endl;
    std::cout << "R=: " << std::bitset<2*n-2>(R) << std::endl;
    */
    //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << std::endl;
   // for (int k1 = 1; k1 <= 2 * n - 2; k1++) {
   //     std::cout << "k: " << k1 << "Q=: " << std::bitset<2 * n - 2>(Q[k1]) << std::endl;
   // }
   // std::cout << std::endl;

    //////////////////////////
    ///R:qx3,...,qxn,qy2,...,qyn
    /////////////////////////

    uint64_t submask;

    uint64_t neg = (((((uint64_t)XP) << (n - 1)) | YP) << 1) & R;
    if (neg > 0) {
        int highestPos = std::bit_width(neg) - 1;
        uint64_t m = 1ull << highestPos;
        //std::cout << "m=: " << std::bitset<2 * n - 2>(m) << std::endl;
        submask = R & (~m);
        //std::cout << "R=: " << std::bitset<2 * n - 2>(R) << std::endl;
    }
    else { submask = R; }
    uint64_t submaskc = submask;

    //uint64_t submask = R;
    uint64_t solut;
    uint32_t XQ, YQ, qcx, qcy;
    do {
        // 打印二进制表示（以 64 位为例）和十进制数值
        //std::cout << std::bitset<64>(submask) << " (" << submask << ")" << std::endl;

        // 核心算法：求下一个子掩码
        // 这个操作会将 submask 中属于 R 的 1 位按二进制减法逻辑递减
        solut = submask;
        int pos = 2 * n - 3;
        for (int k = rank; k > 0; k--) {
            while ((R >> pos) & 1) {
                pos = pos - 1;
            }
            if ((std::popcount(solut & Q[k]) & 1) != (Q[k] & 1)) {
                solut |= (m1 << pos);
            }
            //if ((__popcnt64(solut & Q[k]) & 1) != (Q[k] & 1)) { solut = (solut | (m1 << pos)); }
            pos = pos - 1;
            //std::cout <<" k= "<<k<<"   " << std::bitset<2 * n - 2>(solut) << std::endl;
        }
        //const uint64_t mqx = pow(2, n - 2) - 1;
        //const uint64_t mqy = pow(2, n - 1) - 1;
        XQ = solut >> n;
        YQ = (solut >> 1) & mqy;
        //std::cout<<"submask" << std::bitset<2 * n - 2>(submask) << std::endl;
        //std::cout << "solution" << std::bitset<2 * n - 2>(solut) << std::endl;
        //std::cout << "XQ" << std::bitset<n>(XQ) << std::endl;
        //std::cout << "YQ" << std::bitset<n>(YQ) << std::endl;
        bool flag = true;
        for (int j = n - 1; j > 0; j--) {
            //m2 = m >> (n - j);
            //qcx = (XQt >> (n - j)) ^ (XQt & m2);
            //qcy = (YQt >> (n - j)) ^ (YQt & m2);
            qcx = (XQ >> (n - j)) ^ XQ;
            qcy = (YQ >> (n - j)) ^ YQ;
            //if (((countOnes(qcx & (~P[j][0])) + countOnes(qcy & (~P[j][1]))) != PSr[j]) || ((countOnes((qcx ^ (XP & m2)) & P[j][0]) + countOnes((qcy ^ (YP & m2)) & P[j][1])) != PSi[j])) {
            //if (((__popcnt(qcx & nP[j][0]) + __popcnt(qcy & nP[j][1])) != PSr[j]) || ((__popcnt((qcx ^ XP) & P[j][0]) + __popcnt((qcy ^ YP) & P[j][1])) != PSi[j])) {
            //if ((__popcnt64(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1])) != PSr[j]) || (__popcnt64(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1])) != PSi[j])) {
            if ((std::popcount(static_cast<unsigned long long>(((uint64_t)(qcx & nP[j][0]) << 32) | (qcy & nP[j][1]))) != PSr[j]) ||
                    (std::popcount(static_cast<unsigned long long>(((uint64_t)((qcx ^ XP) & P[j][0]) << 32) | ((qcy ^ YP) & P[j][1]))) != PSi[j])) {

                flag = false;
                break;
            }
        }
        if (flag) {
            cntgood.fetch_add(1, std::memory_order_relaxed);
            //cntgood = cntgood + 1;
            if (XP == YP) cntxpypeq.fetch_add(1, std::memory_order_relaxed);
            std::cout << "cntgood: " << cntgood << "cnt: " << cnt << std::endl;
            std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
            std::cout << "xq: " << std::bitset<n>(XQ) << std::endl;
            std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
            std::cout << "yq: " << std::bitset<n>(YQ) << std::endl;

        }


        submask = (submask - 1) & submaskc;

    } while (submask != submaskc); // 当循环一圈回到 R 时停止

}



void generateXPYP(uint32_t& XP, int& revpos, bool& revx) {
    //const uint32_t my0 = pow(2, (n / 2)) - 1;
    //const uint32_t my1 = pow(2, (n / 2 - 1)) - 1;
    //const uint32_t my2 = pow(2, (n / 2 - 2)) - 1;
    uint32_t YP, yt;
    uint32_t P[n][2];
    uint32_t nP[n][2];
    uint32_t XQ, YQ, qt, qm;
    bool revy;
    int PSr[n] = { 0 };
    int PSi[n] = { 0 };
    bool flag;
    int ipos;
    //const uint64_t my0 = pow(2, ((n - 1) / 2)) - 1;

    uint32_t cx = (XP >> ((n + 1) / 2)) ^ (reverseBits(XP & my0));

    revy = revx;
    for (int k = 1; k <= n - 1; k++) {
        P[n - k][0] = (XP >> k) ^ (XP & (m >> k));
    }

    if (revx) {
        //for (uint32_t ky = 0; ky <= my1; ky++) {
        for (uint32_t ky = (XP >> ((n + 1) / 2)); ky <= my1; ky++) {
            YP = (reverseBits(cx ^ (ky >> 1))) | (ky << ((n - 1) / 2));
            if (YP >= XP) {
                //cntP.fetch_add(1, std::memory_order_relaxed);
                flag = true;
                for (int k = 1; k <= (n - 1) / 2; k++) {
                    //P[n - k][0] = (XP >> k) ^ (XP & (m >> k));
                    P[n - k][1] = (YP >> k) ^ (YP & (m >> k));
                    //P[k][0] = (XP >> (n - k)) ^ (XP & (m >> (n - k)));
                    P[k][1] = (YP >> (n - k)) ^ (YP & (m >> (n - k)));
                    //PSi[k] = (__popcnt(P[k][0]) + __popcnt(P[k][1])) >> 1;
                    //PSi[k] = __popcnt64(((uint64_t)P[k][0] << 32) | P[k][1]) >> 1;
                    PSi[k] = (std::popcount(static_cast<unsigned long long>(P[k][0]))
                        + std::popcount(static_cast<unsigned long long>(P[k][1]))) >> 1;
                    //PSr[k] = k - PSi[k];
                    //PSi[n - k] = (__popcnt(P[n - k][0]) + __popcnt(P[n - k][1])) >> 1;
                    //PSi[n - k] = __popcnt64(((uint64_t)P[n - k][0] << 32) | P[n - k][1]) >> 1;
                    PSi[n - k] = (std::popcount(static_cast<unsigned long long>(P[n - k][0]))
                        + std::popcount(static_cast<unsigned long long>(P[n - k][1]))) >> 1;
                    //PSr[n - k] = n - k - PSi[n - k];
                    //if ((PSr[k] & 1) != (PSr[n - k] & 1)) {//mod 2
                    if ((PSi[k] & 1) == (PSi[n - k] & 1)) {//mod 2
                        flag = false;
                        break;
                    }
                }

                if (flag) {
                    
                    cnt.fetch_add(1, std::memory_order_relaxed);
                    for (int k = 1; k <= n - 1; k++) {
                        PSr[k] = k - PSi[k];
                        nP[k][0] = (~P[k][0]) & (m >> (n - k));
                        nP[k][1] = (~P[k][1]) & (m >> (n - k));
                    }
                    //std::cout << "cnt: " << cnt << std::endl;
                    //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;

                    uint64_t t1, t2;
                    uint64_t Q[2 * n - 1] = { 0 };

                    uint64_t Qg[2 * n - 1] = { 0 };
                    int t3;
                    for (int k = 1; k <= n - 1; k++) {


                        t1 = (nP[k][0] << (n - k)) ^ nP[k][0];
                        t2 = (nP[k][1] << (n - k)) ^ nP[k][1];

                        //const uint64_t mqx = pow(2, n - 2) - 1;
                        //const uint64_t mqy = pow(2, n - 1) - 1;
                        Q[2 * k - 1] = ((t1 & mqx) << n) | ((t2 & mqy) << 1) | (PSr[k] & 1);  //Qx1=qy1=qx2=0

                        t1 = (P[k][0] << (n - k)) ^ P[k][0];
                        t2 = (P[k][1] << (n - k)) ^ P[k][1];
                        //t3 = __popcnt((XP & (m >> (n - k))) & P[k][0]) + __popcnt((YP & (m >> (n - k))) & P[k][1]) + PSi[k];
                        t3 = std::popcount(static_cast<unsigned long long>((XP & (m >> (n - k))) & P[k][0])) + std::popcount(static_cast<unsigned long long>((YP & (m >> (n - k))) & P[k][1])) + PSi[k];
                        Q[2 * k] = ((t1 & mqx) << n) | ((t2 & mqy) << 1) | (t3 & 1);;

                    }
                    /*
                    std::cout << "cnt: " << cnt << "cnt1: " << cnt1 <<  std::endl;
                    for (int k1 = 1; k1 <= 2 * n - 2; k1++) {
                        std::cout << "k: " << k1 << "Q=: " << std::bitset<2 * n - 2>(Q[k1]) << std::endl;
                    }
                    std::cout << std::endl;
                    */
                    int rank = 0;
                    int range = 2 * n - 2;
                    uint64_t R = 0;
                    uint64_t temp;
                    bool solution = true;
                    for (int k1 = 1; k1 <= 2 * n - 2; k1++) {//qyn-1,...,qy2,qxn-1,...,qx2
                        int kt = 0;
                        for (int k2 = rank + 1; k2 <= range; k2++) {//find first eq with Coefficient k1=1
                            if (((Q[k2] >> 1) & (~(Q[k2] >> 1) + 1)) & (m1 << (k1 - 1))) {
                                temp = Q[rank + 1]; Q[rank + 1] = Q[k2]; Q[k2] = temp;
                                kt = k2;  rank = rank + 1;
                                break;
                            }
                        }
                        if (kt != 0) {
                            for (int k2 = rank + 1; k2 <= range; k2++) {
                                if (Q[k2] == 0) {
                                    Q[k2] = Q[range];
                                    range = range - 1;
                                }
                                if (Q[k2] & (m1 << k1)) {
                                    Q[k2] = Q[k2] ^ Q[rank];
                                    if (Q[k2] == 1) { solution = false; rank = 0; break; }
                                }
                            }
                        }
                        else { R = R | (m1 << (k1 - 1)); }
                        if (!solution) { break; }

                    }
                    /*
                    if ((XP == x1) && (YP == y1)) {
                    std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 4>(R) << std::endl;
                    std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                }*/
                    if (solution) {
                        rank_r[rank].fetch_add(1, std::memory_order_relaxed);
                        cnt1.fetch_add(1, std::memory_order_relaxed);
                        cnt2.fetch_add(1, std::memory_order_relaxed);
                        //rank_r[rank] = rank_r[rank] + 1;
                        //cnt1 = cnt1 + 1;
                        //cnt2 = cnt2 + 1;
                        /*
                        std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                        std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                        std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank  << std::endl;
                        for (int k1 = 1; k1 <= 2 * n - 2; k1++) {
                            std::cout << "k: " << k1<<"Q=: " << std::bitset<2 * n - 2>(Q[k1]) << std::endl;
                        }
                        std::cout << std::endl;
                        */
                        R = R << 1;
                        /*
                        if (rank == (n - 1)) {
                            std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                            std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                        }
                        */
                        Solve(XP, YP, rank, Q, R, P, nP, PSr, PSi);
                        /*
                        if (XP == YP) {
                            cnt2 = cnt2 + 1;
                        }
                        ipos = 0;
                        for (int k = 1; k <= n; k++) { //first i postion for XP
                            if (((XP >> (n - k)) & 1) == 1) {
                                ipos = k;
                                break;

                            }
                        }


                        XQ = 0; YQ = 1;
                        qt = 0;
                        qm = 0;
                        qt = qt | (PSr[1] & 1);
                        for (int k = 2; k <= n / 2; k++) {
                            qt = qt | (((PSr[k] & 1) ^ (PSr[k - 1] & 1)) << (k - 1));
                        }
                        for (int k = 1; k <= n / 2; k++) {
                            qm = qm | (((((qt >> (k - 1)) & 1) + ((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((XP >> (n - k)) & 1) + ((YP >> (n - k)) & 1)) >> 1)) & 1) << (k - 1));
                        }

                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "revx" <<revx << "revy" << revy << std::endl;
                        bool swapxy;
                        if (XP == YP) { swapxy = 1; }
                        else { swapxy = 0; }
                        search1(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, ipos, revx, revy, swapxy);
                        */
                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 2>(R) << std::endl;
                        //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                        //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 4>(R) << std::endl;
                        //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                        //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;

                        //std::cout << "qm: " << std::bitset<n>(qm) << std::endl;
                        //std::cout << "qt: " << std::bitset<n>(qm) << std::endl;
                        //uint32_t XQt, YQt, qcx, qcy;
                        //search1(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, cnt, revx, revy);
                    }
                }
            }
        }
    }
    else {
        //const uint64_t my2 = pow(2, ((n + 1) / 2 - 1)) - 1;
        uint32_t crev2 = my0 >> revpos;
        //uint32_t crev1 = ~crev2;
        //(((XP >> (n / 2))& crev1)<<1) | ((XP >> (n / 2))& crev2)
        //const uint64_t my1 = pow(2, ((n + 1) / 2 - 1)) - 1;

        //for (uint32_t ky = 0; ky <= my2; ky++) {
        for (uint32_t ky = ((((XP >> ((n - 1) / 2)) & ~crev2) >> 1) | ((XP >> ((n - 1) / 2)) & crev2)); ky <= my2; ky++) {

            //for (uint32_t ky = 0; ky <= ((((XP >> (n / 2)) & crev1) << 1) | ((XP >> (n / 2)) & crev2)); ky++) {
            //yt = ((ky >> (((n + 1) / 2) - revpos)) << (((n + 1) / 2) - revpos + 1)) | (ky & (my0 >> revpos));
            yt = ((ky & ~crev2) << 1) | (ky & crev2);
            //YP = (reverseBits(cx ^ yt)) | (yt << (n / 2));
            YP = (reverseBits(cx ^ (yt >> 1))) | (yt << ((n - 1) / 2));

            if (YP >= XP) {
                //cntP.fetch_add(1, std::memory_order_relaxed);
                flag = true;
                for (int k = 1; k <= (n - 1) / 2; k++) {
                    //P[n - k][0] = (XP >> k) ^ (XP & (m >> k));
                    P[n - k][1] = (YP >> k) ^ (YP & (m >> k));
                    //P[k][0] = (XP >> (n - k)) ^ (XP & (m >> (n - k)));
                    P[k][1] = (YP >> (n - k)) ^ (YP & (m >> (n - k)));
                    //PSi[k] = (__popcnt(P[k][0]) + __popcnt(P[k][1])) >> 1;
                    PSi[k] = (std::popcount(static_cast<unsigned long long>(P[k][0]))
                        + std::popcount(static_cast<unsigned long long>(P[k][1]))) >> 1;
                    //PSr[k] = k - PSi[k];
                    //PSi[n - k] = (__popcnt(P[n - k][0]) + __popcnt(P[n - k][1])) >> 1;
                    //PSi[n - k] = __popcnt64(((uint64_t)P[n - k][0] << 32) | P[n - k][1]) >> 1;
                    PSi[n - k] = (std::popcount(static_cast<unsigned long long>(P[n - k][0]))
                        + std::popcount(static_cast<unsigned long long>(P[n - k][1]))) >> 1;
                    //PSr[n - k] = n - k - PSi[n - k];
                    //if ((PSr[k] & 1) != (PSr[n - k] & 1)) {//mod 2
                    if ((PSi[k] & 1) == (PSi[n - k] & 1)) {//mod 2
                        flag = false;
                        break;
                    }

                }

                if (flag) {
                    cnt.fetch_add(1, std::memory_order_relaxed);
                    //cnt = cnt + 1;


                    for (int k = 1; k <= n - 1; k++) {
                        PSr[k] = k - PSi[k];
                        nP[k][0] = (~P[k][0]) & (m >> (n - k));
                        nP[k][1] = (~P[k][1]) & (m >> (n - k));
                    }
                    //std::cout << "cnt: " << cnt << std::endl;
                    //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;

                    uint64_t t1, t2;
                    uint64_t Q[2 * n - 1] = { 0 };

                    uint64_t Qg[2 * n - 1] = { 0 };
                    int t3;
                    for (int k = 1; k <= n - 1; k++) {


                        t1 = (nP[k][0] << (n - k)) ^ nP[k][0];
                        t2 = (nP[k][1] << (n - k)) ^ nP[k][1];

                        //const uint64_t mqx = pow(2, n - 2) - 1;
                        //const uint64_t mqy = pow(2, n - 1) - 1;
                        Q[2 * k - 1] = ((t1 & mqx) << n) | ((t2 & mqy) << 1) | (PSr[k] & 1);  //Qx1=qy1=qx2=0

                        t1 = (P[k][0] << (n - k)) ^ P[k][0];
                        t2 = (P[k][1] << (n - k)) ^ P[k][1];
                        //t3 = __popcnt((XP & (m >> (n - k))) & P[k][0]) + __popcnt((YP & (m >> (n - k))) & P[k][1]) + PSi[k];
                        t3 = std::popcount(static_cast<unsigned long long>((XP & (m >> (n - k))) & P[k][0])) + std::popcount(static_cast<unsigned long long>((YP & (m >> (n - k))) & P[k][1])) + PSi[k];
                        Q[2 * k] = ((t1 & mqx) << n) | ((t2 & mqy) << 1) | (t3 & 1);;

                    }
                    //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << std::endl;
                    //std::cout << "XP: " << std::bitset<n >(XP) << std::endl;
                    //std::cout << "YP: " << std::bitset<n >(YP) << std::endl;
                    /*
                    for (int k1 = 1; k1 <= 2 * n - 2; k1++) {
                        std::cout << "k: " << k1 << "Q=: " << std::bitset<2 * n - 2>(Q[k1]) << std::endl;
                    }
                    std::cout << std::endl;
                    */
                    int rank = 0;
                    int range = 2 * n - 2;
                    uint64_t R = 0;
                    uint64_t temp;
                    bool solution = true;
                    for (int k1 = 1; k1 <= 2 * n - 3; k1++) {//qyn-1,...,qy2,qxn-1,...,qx2
                        int kt = 0;
                        for (int k2 = rank + 1; k2 <= range; k2++) {//find first eq with Coefficient k1=1
                            if (((Q[k2] >> 1) & (~(Q[k2] >> 1) + 1)) & (m1 << (k1 - 1))) {
                                temp = Q[rank + 1]; Q[rank + 1] = Q[k2]; Q[k2] = temp;
                                kt = k2;  rank = rank + 1;
                                break;
                            }
                        }
                        if (kt != 0) {
                            for (int k2 = rank + 1; k2 <= range; k2++) {
                                if (Q[k2] == 0) {
                                    Q[k2] = Q[range];
                                    range = range - 1;
                                }
                                if (Q[k2] & (m1 << k1)) {
                                    Q[k2] = Q[k2] ^ Q[rank];
                                    if (Q[k2] == 1) { solution = false; rank = 0; break; }
                                }
                            }
                        }
                        else { R = R | (m1 << (k1 - 1)); }
                        if (!solution) { break; }

                    }
                    /*
                    if ((XP == x1) && (YP == y1)) {
                    std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 4>(R) << std::endl;
                    std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                    std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                }*/
                    if (solution) {
                        /*
                        std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << std::endl;
                        for (int k1 = 1; k1 <= 2 * n - 2; k1++) {
                            std::cout << "k: " << k1 << "Q=: " << std::bitset<2 * n - 2>(Q[k1]) << std::endl;
                        }
                        std::cout << std::endl;
                        */
                        rank_r[rank].fetch_add(1, std::memory_order_relaxed);
                        //rank_r[rank] = rank_r[rank] + 1;
                        cnt1.fetch_add(1, std::memory_order_relaxed);
                        //cnt1 = cnt1 + 1;
                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank  << std::endl;
                        R = R << 1;
                        /*
                        if (rank == (n - 1)) {
                            std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                            std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                        }
                        */
                        Solve(XP, YP, rank, Q, R, P, nP, PSr, PSi);
                        /*
                        if (XP == YP) {
                            cnt2 = cnt2 + 1;
                        }
                        ipos = 0;
                        for (int k = 1; k <= n; k++) { //first i postion for XP
                            if (((XP >> (n - k)) & 1) == 1) {
                                ipos = k;
                                break;

                            }
                        }


                        XQ = 0; YQ = 1;
                        qt = 0;
                        qm = 0;
                        qt = qt | (PSr[1] & 1);
                        for (int k = 2; k <= n / 2; k++) {
                            qt = qt | (((PSr[k] & 1) ^ (PSr[k - 1] & 1)) << (k - 1));
                        }
                        for (int k = 1; k <= n / 2; k++) {
                            qm = qm | (((((qt >> (k - 1)) & 1) + ((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((((XP >> (k - 1)) & 1) + ((YP >> (k - 1)) & 1) + ((XP >> (n - k)) & 1) + ((YP >> (n - k)) & 1)) >> 1)) & 1) << (k - 1));
                        }

                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "revx" <<revx << "revy" << revy << std::endl;
                        bool swapxy;
                        if (XP == YP) { swapxy = 1; }
                        else { swapxy = 0; }
                        search1(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, ipos, revx, revy, swapxy);
                        */
                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 2>(R) << std::endl;
                        //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                        //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;
                        //std::cout << "cnt: " << cnt << "cnt1: " << cnt1 << "rank: " << rank << "solution:" << solution << "R: " << std::bitset<2 * n - 4>(R) << std::endl;
                        //std::cout << "xp: " << std::bitset<n>(XP) << std::endl;
                        //std::cout << "yp: " << std::bitset<n>(YP) << std::endl;

                        //std::cout << "qm: " << std::bitset<n>(qm) << std::endl;
                        //std::cout << "qt: " << std::bitset<n>(qm) << std::endl;
                        //uint32_t XQt, YQt, qcx, qcy;
                        //search1(XP, YP, XQ, YQ, qm, P, nP, PSr, PSi, 2, cnt, revx, revy);
                    }
                }
            }
        }
    }

}



/*
void generateXP(uint32_t& XP, int t, int& revpos, bool& revx) {
    uint32_t XP1;
    if (t == ((n + 1) / 2)) {
        //cout << std::bitset<n>(XP) << endl;
        //generateXPYP(XP, revpos, revx);//0
        //if ((reverseBits(XP >> ((n + 1) / 2))) == ((~XP) & my1)) {
        //    generateXPYP1(XP);//0
        //}
        //else{
            generateXPYP(XP, revpos, revx);//0
            XP1 = XP | (1 << (t - 1));//1  1
            //cout << std::bitset<n>(XP1) << endl;
            generateXPYP(XP1, revpos, revx);
        //}
    }
    else {
        generateXP(XP, t + 1, revpos, revx);//0 0
        XP1 = XP | (1 << (t - 1));
        generateXP(XP1, t + 1, revpos, revx);//0 1
        XP1 = XP | (1 << (n - t));
        generateXP(XP1, t + 1, revpos, revx);//1 0
        XP1 = XP | (1 << (t - 1)) | (1 << (n - t));
        generateXP(XP1, t + 1, revpos, revx);//1 1
    }
}
*/

void generateXP(uint32_t XP, int t, int revpos, bool revx) {
    uint32_t XP1;
    for (uint32_t k = 0; k < ((1 << (n - 2 * t + 2))); k++) {
        XP1 = XP | (k << (t - 1));
        generateXPYP(XP1, revpos, revx);
    }

}




void generateXP0(uint32_t XP, int t, int revpos, bool revx) {
    uint32_t XP1;
    if (t == ((n + 1) / 2)) {
        //cout << std::bitset<n>(XP) << endl;
        generateXPYP(XP, revpos, revx);//0
        XP1 = XP | (1 << (t - 1));//1  1
        //cout << std::bitset<n>(XP1) << endl;
        generateXPYP(XP1, revpos, revx);
        //XP1 = XP | (1 << (n - t));
        //cout << std::bitset<n>(XP1) << endl;
        //generateXPYP(XP1, revpos, revx);
    }
    else {

        generateXP0(XP, t + 1, revpos, revx);//0 0

        XP1 = XP | (1 << (t - 1)) | (1 << (n - t));
        generateXP0(XP1, t + 1, revpos, revx);//1 1

        XP1 = XP | (1 << (t - 1));
        revpos = t; revx = 0;
        generateXP(XP1, t + 1, revpos, revx);//0 1
        revpos = 0; revx = 1;
    }
}

void generateXP1(uint32_t XP, int t, int revpos, bool revx) {
    uint32_t XP1;
    if (t == ((n + 1) / 2)) {
        //cout << std::bitset<n>(XP) << endl;
        //generateXPYP(XP, revpos, revx);//0
        //if ((reverseBits(XP >> ((n + 1) / 2))) == ((~XP) & my1)) {
        //    generateXPYP1(XP);//0
        //}
        //else{
        revx = 0; revpos = t;
        generateXPYP(XP, revpos, revx);//0
        revpos = 0; revx = 1;
        //XP1 = XP | (1 << (t - 1));//1  1
        //cout << std::bitset<n>(XP1) << endl;
        //generateXPYP(XP1, revpos, revx);
        //}
    }
    else {

        XP1 = XP | (1 << (t - 1));
        generateXP1(XP1, t + 1, revpos, revx);//0 1
        XP1 = XP | (1 << (n - t));
        generateXP1(XP1, t + 1, revpos, revx);//1 0
        revx = 0; revpos = t;
        generateXP(XP, t + 1, revpos, revx);//0 0
        revpos = 0; revx = 1;

    }
}


void FXP(const XPRecord& record) {
    // 读取第 k 组数据
    std::uint32_t XP = record.XP;
    int revpos = record.revpos;
    bool revx = record.revx;
    bool revnx = record.revnx;
    //std::cout << "XP = " << std::bitset<n>(XP)<< ", revpos = " << revpos<< ", revx = " << std::boolalpha << revx << '\n';

    // 在这里使用 XP、revpos、revx 进行后续计算
    if (revx == 1) { generateXP0(XP, l + 1,0,1); }
    else if (revnx == 1) { generateXP1(XP, l + 1, 0, 1); }
    else { generateXP(XP, l + 1, revpos, 0); }

}


void preXP(uint32_t XP, int t, int revpos, bool revx, bool revnx) {
    uint32_t XP1;
    if (t == l + 1) {
        A.push_back(XPRecord{ XP,revpos,revx,revnx});
        cntpre++;
    }
    else {
        if (revnx == 1)
            preXP(XP, t + 1, t, revx, 0);//0 0
        else
            preXP(XP, t + 1, revpos, revx, 0);//0 0

        if (revnx == 0) {
            XP1 = XP | (m1 << (t - 1)) | (m1 << (n - t));
            preXP(XP1, t + 1, revpos, revx, revnx);//1 1
        }

        if (revx == 0) {
            XP1 = XP | (m1 << (n - t));
            preXP(XP1, t + 1, revpos, revx, revnx);//1  0
        }

        XP1 = XP | (m1 << (t - 1));
        if (revx == 1) 
            preXP(XP1, t + 1, t, 0, revnx);//0  1
        else
            preXP(XP1, t + 1, revpos, 0, revnx);//0  1

    }
}


int main() {

    static std::ofstream g_log(std::string("cgolay_n_") + std::to_string(n) + ".log");
    //static std::ofstream g_log("cgolay10.log");
    std::cout.rdbuf(g_log.rdbuf());
    uint32_t XP;
    bool revx,revnx;
    int revpos;


        //////////////////
        // xp1=xpn=0,yp1=ypn=0
        ///////////////////
    XP = 0; revpos = 0; revx = 1;revnx = 0;
    preXP(XP, 3, revpos, revx,revnx);//00 00
    //generateXP0(XP, 3, revpos, revx);//00 00
    XP = 2; revpos = 2; revx = 0;revnx = 0;
    preXP(XP, 3, revpos, revx, revnx);//00 00
    //generateXP(XP, 3, revpos, revx); //00 10
    //////////////////
    // xp1=yp1=0,xpn=ypn=1
    ///////////////////
    XP = 1; revpos = 2; revx = 0;revnx = 0;
    preXP(XP, 3, revpos, revx, revnx);//00 00
    //generateXP(XP, 3, revpos, revx); //00 01
    XP = 3; revpos = 0; revx = 0;revnx = 1;
    preXP(XP, 3, revpos, revx, revnx);//00 00
    //generateXP1(XP, 3, revpos, revx); //00 11

    

   

    // 记录开始时间
    auto start = std::chrono::high_resolution_clock::now();

    {
    #pragma omp parallel for num_threads(512) schedule(dynamic, 1)  
        for (int k = 0; k < A.size(); ++k) {
            FXP(A[k]);
        }
    }
    // 记录结束时间
    auto end = std::chrono::high_resolution_clock::now();
    // 计算持续时间
   // auto duration_hours = std::chrono::duration_cast<std::chrono::hours>(end - start);
    // 输出运行时间

   // std::cout << "程序运行时间：" << duration_hours.count() << " 小时" << std::endl;

    // 获取总纳秒数
    auto duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start);
    auto total_seconds = duration_ns.count() / 1'000'000'000.0;

    // 计算小时、分钟、秒
    int hours = static_cast<int>(total_seconds) / 3600;
    int minutes = (static_cast<int>(total_seconds) % 3600) / 60;
    double seconds = total_seconds - hours * 3600 - minutes * 60;

    std::cout << "程序运行时间：" << hours << " 小时 "
        << minutes << " 分钟 "
        << std::fixed << std::setprecision(3) << seconds << " 秒" << std::endl;

    // 或者直接显示总小时数（包含小数）
    double total_hours = total_seconds / 3600.0;
    std::cout << "程序运行时间：" << std::fixed << std::setprecision(6)
        << total_hours << " 小时" << std::endl;

    //XP = 1; revpos = 1; revx = false;
    //generateXP1(XP, 3, revpos, revx);//00 01
    //XP = 2; revpos = 2; revx = false;
    //generateXP1(XP, 3, revpos, revx);//00 10
    //XP = 3; revpos = 1; revx = false;
    //generateXP1(XP, 3, revpos, revx);//00 11

    //std::time_t now = std::time(0);
    //std::tm* ltm = std::localtime(&now);
    //std::cout <<  "time:" << 1900 + ltm->tm_year << ":" << 1 + ltm->tm_mon << ":" << ltm->tm_mday << ":" << ltm->tm_hour << ":" << ltm->tm_min << ":" << ltm->tm_sec << std::endl;


    cout<< "cnt=: " << cnt << "cnt1=: " << cnt1 << "cnt2=: " << cnt2 << endl;
    cout << "cntgood=: " << cntgood << "cntxpypeq " << cntxpypeq << endl;
    for (int k = 1; k < 2 * n; k++)
        cout << "rank=: " << k << "ranknum=: " << rank_r[k] << endl;
     cout << "cntpre=: " << cntpre << endl;
    //ltm = std::localtime(&now);
    //std::cout << "time:" << 1900 + ltm->tm_year << ":" << 1 + ltm->tm_mon << ":" << ltm->tm_mday << ":" << ltm->tm_hour << ":" << ltm->tm_min << ":" << ltm->tm_sec << std::endl;
}





