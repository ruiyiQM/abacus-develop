#include "gtest/gtest.h"
#include "gmock/gmock.h"
#include "source_io/module_wf/read_wfc_nao.h"
#include "source_basis/module_ao/parallel_orbitals.h"
#include "source_io/module_wf/write_wfc_nao.h"
#include "source_base/module_out/filename.h"
#include "source_base/global_function.h"
#include "source_base/module_parallel/para_mpi_func.h"
#include "source_base/module_parallel/para_world.h"

#include "source_base/parallel_common.h"

#include <cstdio>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>

/************************************************
 *  unit test of functions in read_wfc_nao.cpp
 ***********************************************/

namespace
{
// Domain-aware barrier wrapper (no direct MPI calls in tests); no-op in serial builds.
void world_barrier()
{
#ifdef __MPI
    const Parallel::ParaWorld world = Parallel::ParaWorld::make_mpi("test_read_wfc_nao", MPI_COMM_WORLD);
    Parallel::barrier(world);
#endif
}
} // namespace

/**
 * - Tested Functions:
 *   - distri_wfc_nao()
 *     - calculate memory required.
 *   - read_wfc_nao()
 *     - read wave functions from file.
 */

class ReadWfcNaoTest : public ::testing::Test
{
protected:
    int my_rank = 0;
    int nproc = 1;
    std::string binary_test_dir;
    const std::vector<ModuleBase::Vector3<double>> no_kpoints;
    const bool strict_kvec = true;

    void SetUp() override
    {
#ifdef __MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &nproc);
#endif
        if (my_rank == 0)
        {
            std::random_device random;
            const unsigned int nonce = random();
            binary_test_dir = testing::TempDir() + "read_wfc_nao_" + std::to_string(nonce) + "/";
        }
#ifdef __MPI
        Parallel_Common::bcast_string(binary_test_dir);
#endif
        ModuleBase::GlobalFunc::MAKE_DIR(binary_test_dir);
        world_barrier();
    }

    void TearDown() override
    {
        world_barrier();
        if (my_rank == 0)
        {
            std::remove((binary_test_dir + "wf_nao.dat").c_str());
            std::remove((binary_test_dir + "wf_nao.txt").c_str());
            std::remove((binary_test_dir + "wfk1_nao.dat").c_str());
            std::remove(binary_test_dir.substr(0, binary_test_dir.size() - 1).c_str());
        }
        world_barrier();
    }

    void initialize_parallel_orbitals(Parallel_Orbitals& para, const int nlocal, const int nbands)
    {
#ifdef __MPI
        std::ofstream ofs_running, ofs_warning;
        para.para_2d().init(nlocal, nlocal, 1, MPI_COMM_WORLD, false);
        para.set_wfc_and_mo_sizes(nbands, ofs_running, ofs_warning);
        para.set_wfc_and_mo_layouts(nlocal, nbands);
#else
        para.para_2d().set_serial(nlocal, nlocal);
        para.nrow_bands = nlocal;
        para.ncol_bands = nbands;
#endif
    }
};


TEST_F(ReadWfcNaoTest,ReadWfcNao)
{
      //Global variables
      const int nbands = 3;
      const int nlocal = 3;
      const std::string readin_dir = "./support/";
      const int nks = 1;
      const int nspin = 1;
      int my_rank = 0;

      Parallel_Orbitals ParaV;
#ifdef __MPI
      MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
      std::ofstream ofs_running, ofs_warning;
      ParaV.para_2d().init(nlocal, nlocal, 1, MPI_COMM_WORLD, false);
      ParaV.set_wfc_and_mo_sizes(nbands, ofs_running, ofs_warning);
      ParaV.set_wfc_and_mo_layouts(nlocal, nbands);
#else
      ParaV.para_2d().set_serial(nlocal, nlocal);
      ParaV.nrow_bands = nlocal;
      ParaV.ncol_bands = nbands;
#endif

      psi::Psi<double> psid;
      ModuleBase::matrix ekb;
      ModuleBase::matrix wg;
      ekb.create(nks,nbands);
      wg.create(nks,nbands);

      std::vector<int> ik2iktot = {0};
      const int nkstot = 1;

      // Act
	  ModuleIO::read_wfc_nao(readin_dir, ParaV, psid,
			  ekb, wg, ik2iktot, nkstot, nspin, false, no_kpoints, strict_kvec);
      // Assert
      EXPECT_NEAR(ekb(0,1),0.31482195194888534794941393,1e-5);
      EXPECT_NEAR(wg(0,1),0.0,1e-5);
      if (my_rank == 0)
      {
            EXPECT_NEAR(psid(0,0,0),5.3759239842e-01,1e-5);
      }
}

TEST_F(ReadWfcNaoTest, ReadWfcNaoPart)
{
    //Global variables
    const int nbands = 2;
    const int skip_band = 1;
    const int nlocal = 3;
    const std::string readin_dir = "./support/";
    const int nks = 1;
    const int nspin = 1;
    const int nstep = -1;
    int my_rank = 0;

    Parallel_Orbitals ParaV;
#ifdef __MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);
    std::ofstream ofs_running, ofs_warning;
    ParaV.para_2d().init(nlocal, nlocal, 1, MPI_COMM_WORLD, false);
    ParaV.set_wfc_and_mo_sizes(nbands, ofs_running, ofs_warning);
    ParaV.set_wfc_and_mo_layouts(nlocal, nbands);
#else
    ParaV.para_2d().set_serial(nlocal, nlocal);
    ParaV.nrow_bands = nlocal;
    ParaV.ncol_bands = nbands;
#endif 

    psi::Psi<double> psid;
    ModuleBase::matrix ekb;
    ModuleBase::matrix wg;
    ekb.create(nks, nbands);
    wg.create(nks, nbands);

	std::vector<int> ik2iktot = {0};
	const int nkstot = 1;

	// Act
	ModuleIO::read_wfc_nao(readin_dir, ParaV, psid,
			ekb, wg, ik2iktot, nkstot, nspin, false, no_kpoints, strict_kvec, skip_band, nstep);

    // Assert
    EXPECT_NEAR(ekb(0, 1), 7.4141254894954844445464914e-01, 1e-5);
    if (my_rank == 0)
    {
        EXPECT_NEAR(psid(0, 0, 0), 1.8587183851, 1e-5);
    }
}

TEST_F(ReadWfcNaoTest, ReadBinaryGamma)
{
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.5;
    ekb_source(0, 1) = 0.7;
    wg_source(0, 0) = 2.0;
    wg_source(0, 1) = 0.0;
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(binary_test_dir + "wf_nao.dat",
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       true, no_kpoints, strict_kvec));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 0));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 1));
    EXPECT_DOUBLE_EQ(wg(0, 0), wg_source(0, 0));
    EXPECT_DOUBLE_EQ(wg(0, 1), wg_source(0, 1));
    if (my_rank == 0)
    {
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0), coefficients[0]);
    }
}

TEST_F(ReadWfcNaoTest, ReadTextWithCommentHeader)
{
    // Text files carrying the provenance header (version/timestamp/step)
    // must stay readable: the reader skips leading '#' comment lines.
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.5;
    ekb_source(0, 1) = 0.7;
    wg_source(0, 0) = 2.0;
    wg_source(0, 1) = 0.0;
    if (my_rank == 0)
    {
        const std::string header = "# ABACUS version: test\n"
                                   "# Written at 2026-01-01 00:00:00\n"
                                   "# Ionic_Step 1 (spin up)\n";
        ModuleIO::wfc_nao_write2file(binary_test_dir + "wf_nao.txt",
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     false,
                                     false,
                                     header);
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       false, no_kpoints, strict_kvec));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 0));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 1));
    EXPECT_DOUBLE_EQ(wg(0, 0), wg_source(0, 0));
    EXPECT_DOUBLE_EQ(wg(0, 1), wg_source(0, 1));
    if (my_rank == 0)
    {
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0), coefficients[0]);
    }
}

TEST_F(ReadWfcNaoTest, ReadBinaryGammaFloat)
{
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.5;
    ekb_source(0, 1) = 0.7;
    wg_source(0, 0) = 2.0;
    wg_source(0, 1) = 0.0;
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(binary_test_dir + "wf_nao.dat",
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<float> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       true, no_kpoints, strict_kvec));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 0));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 1));
    EXPECT_DOUBLE_EQ(wg(0, 0), wg_source(0, 0));
    EXPECT_DOUBLE_EQ(wg(0, 1), wg_source(0, 1));
    if (my_rank == 0)
    {
        EXPECT_FLOAT_EQ(psi_read(0, 0, 0), static_cast<float>(coefficients[0]));
    }
}

TEST_F(ReadWfcNaoTest, ReadBinaryComplex)
{
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<std::complex<double>> coefficients
        = {{0.1, -0.1}, {0.2, -0.2}, {0.3, -0.3}, {1.1, 0.4}, {1.2, 0.5}, {1.3, 0.6}};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.4;
    ekb_source(0, 1) = 0.8;
    wg_source(0, 0) = 1.0;
    wg_source(0, 1) = 0.0;
    const std::vector<ModuleBase::Vector3<double>> kpoints = {{0.25, 0.0, 0.0}};
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file_complex(binary_test_dir + "wfk1_nao.dat",
                                             coefficients.data(),
                                             nlocal,
                                             0,
                                             kpoints[0],
                                             ekb_source,
                                             wg_source,
                                             true,
                                             false,
                                             "");
    }
    world_barrier();

    psi::Psi<std::complex<double>> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       true, kpoints, strict_kvec));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 0));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 1));
    EXPECT_DOUBLE_EQ(wg(0, 0), wg_source(0, 0));
    EXPECT_DOUBLE_EQ(wg(0, 1), wg_source(0, 1));
    if (my_rank == 0)
    {
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0).real(), coefficients[0].real());
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0).imag(), coefficients[0].imag());
    }
}

namespace
{
class CartesianWfcTest : public ReadWfcNaoTest
{
  protected:
    using Point = ModuleBase::Vector3<double>;
    using Points = std::vector<Point>;
    enum class Record
    {
        Normal,
        StaleAlternate,
        WrongOrdinal,
        Truncated
    };

    Parallel_Orbitals para;
    const int nlocal = 3;
    const int nbands = 2;

    void SetUp() override
    {
        ReadWfcNaoTest::SetUp();
        initialize_parallel_orbitals(para, nlocal, nbands);
    }

    const int skip = 1;

    std::vector<std::string> write_records(
        const Points &file,
        const Points &expected,
        const bool binary,
        const int nspin,
        const Record record,
        const std::vector<int> &indices)
    {
        const int nk = file.size();
        const int type = binary ? 2 : 1;
        const int stored_bands = nbands + skip;
        const int rows = nk + 1;
        ModuleBase::matrix energies(rows, stored_bands);
        ModuleBase::matrix weights(rows, stored_bands);
        std::vector<std::string> paths;
        for (int ik = 0; ik < nk; ++ik)
        {
            const int index = record == Record::WrongOrdinal ? ik + 1 : ik;
            const double marker = ik + 0.25;
            energies(index, skip) = marker;
            weights(index, skip) = 0.5;
            const std::complex<double> value(marker, -marker);
            const int count = nlocal * stored_bands;
            std::vector<std::complex<double>> coefficients(count);
            coefficients[nlocal] = value;
            const std::string fixed =
                ModuleIO::filename_output(binary_test_dir, "wf", "nao", ik, indices, nspin, nk, type, 1, false, 0);
            paths.push_back(fixed);
            std::string selected = fixed;
            if (record == Record::StaleAlternate)
            {
                ModuleIO::wfc_nao_write2file_complex(
                    fixed, coefficients.data(), nlocal, index, expected[ik], energies, weights, binary, false, "");
                selected =
                    ModuleIO::filename_output(binary_test_dir, "wf", "nao", ik, indices, nspin, nk, type, 2, false, 0);
                paths.push_back(selected);
            }
            ModuleIO::wfc_nao_write2file_complex(
                selected, coefficients.data(), nlocal, index, file[ik], energies, weights, binary, false, "");
            if (record == Record::Truncated)
            {
                std::ifstream input(selected, std::ios::binary);
                const std::istreambuf_iterator<char> begin(input);
                const std::istreambuf_iterator<char> end;
                const std::string bytes(begin, end);
                input.close();
                const std::size_t length = bytes.size() / 2;
                std::ofstream output(selected, std::ios::binary);
                output.write(bytes.data(), length);
            }
        }
        return paths;
    }

    void check_diagnostics(const std::string &text, const int mismatches, const bool strict)
    {
        const std::string prefix = "Cartesian k-vector mismatch in " + binary_test_dir;
        int count = 0;
        std::size_t pos = text.find(prefix);
        while (pos != std::string::npos)
        {
            ++count;
            const std::size_t next = pos + prefix.size();
            pos = text.find(prefix, next);
        }
        if (mismatches >= 0)
        {
            const int reports = strict && mismatches > 0 ? 1 : mismatches;
            EXPECT_EQ(count, reports) << text;
        }
        if (mismatches > 0)
        {
            for (const char *field : {" at k-point ",
                     "k_file=", "k_expected=", "s=", "residual=", "tolerance=", "symmetry", "KPT order", "lat0"})
            {
                EXPECT_NE(text.find(field), std::string::npos) << text;
            }
        }
    }

    // Exercise both policies on the same files. A negative count denotes
    // structural corruption, which must fail even for a file guess.
    void check(
        const Points &file,
        const Points &expected,
        const bool binary,
        const int nspin,
        const int mismatches,
        const Record record)
    {
        SCOPED_TRACE(
            testing::Message() << "binary=" << binary << " first point=" << file.front()
                               << " last point=" << file.back());
        const int nk = file.size();
        std::vector<int> indices(nk);
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<std::string> paths;
        if (my_rank == 0)
        {
            paths = write_records(file, expected, binary, nspin, record, indices);
        }
        world_barrier();
        for (const bool strict : {true, false})
        {
            psi::Psi<std::complex<double>> psi;
            ModuleBase::matrix ekb(nk, nbands);
            ModuleBase::matrix wg(nk, nbands);
            std::ostringstream log;
            std::streambuf *previous = std::cout.rdbuf(log.rdbuf());
            const bool ok = ModuleIO::read_wfc_nao(
                binary_test_dir, para, psi, ekb, wg, indices, nk, nspin, binary, expected, strict, skip, 0);
            std::cout.rdbuf(previous);
            const bool should_load = mismatches == 0 || (!strict && mismatches > 0);
            EXPECT_EQ(ok, should_load) << log.str();
            if (my_rank == 0)
            {
                const std::string text = log.str();
                check_diagnostics(text, mismatches, strict);
            }
            if (ok)
            {
                for (int ik = 0; ik < nk; ++ik)
                {
                    const double marker = ik + 0.25;
                    EXPECT_DOUBLE_EQ(ekb(ik, 0), marker);
                    EXPECT_DOUBLE_EQ(wg(ik, 0), 0.5);
                    if (my_rank == 0)
                    {
                        const std::complex<double> value(marker, -marker);
                        EXPECT_EQ(psi(ik, 0, 0), value);
                    }
                }
            }
        }
        if (my_rank == 0)
        {
            for (const std::string &path : paths)
            {
                std::remove(path.c_str());
            }
        }
    }
};

TEST_F(CartesianWfcTest, GammaAndChangeOfLatticeUnits)
{
    const Point gamma;
    const Point floor(1e-12, 0, 0);
    const Point above(1.01e-12, 0, 0);
    const Point cutoff(1e-6, 0, 0);
    const Point tiny(1.01e-6, 0, 0);
    const double fraction = 1.0 / 3.0;
    const Point third(fraction, 0, 0);
    const Point tilted(-0.123456789, 0.234567891, 0.345678912);
    const double scale = 10.2 / 1.8897268778;
    const Points original = {gamma, third, tilted, gamma};
    const Points rescaled = {gamma, third / scale, tilted / scale, gamma};
    for (const bool binary : {true, false})
    {
        check(original, original, binary, 1, 0, Record::Normal);
        check(original, rescaled, binary, 1, 0, Record::Normal);
        check({floor, gamma}, {gamma, cutoff}, binary, 1, 0, Record::Normal);
        check({above}, {gamma}, binary, 1, 1, Record::Normal);
        check({cutoff}, {cutoff}, binary, 1, 1, Record::Normal);
        check({tiny}, {tiny}, binary, 1, 0, Record::Normal);
    }
}

TEST_F(CartesianWfcTest, SinglePositiveScaleAcrossSpins)
{
    const Point x(1, 0, 0);
    const Point y(0, 1, 0);
    const Point z(0, 0, 1);
    const Point minus_x(-1, 0, 0);
    const Point zero;
    const Point twice(2, 0, 0);
    const Point tilted(1, 1, 1);
    const Points wrong = {{2, 1, 1}, {1, 2, 1}, {1, 1, 2}};
    for (const bool binary : {true, false})
    {
        for (const Point &point : wrong)
        {
            check({point}, {tilted}, binary, 1, 1, Record::Normal);
        }
        check({zero, y}, {x, y}, binary, 1, 2, Record::Normal);
        check({minus_x, x}, {x, minus_x}, binary, 1, 2, Record::Normal);
        check({x, twice}, {x, x}, binary, 1, 1, Record::Normal);
        check({x, z, twice, z}, {x, z, x, z}, binary, 2, 1, Record::Normal);
        check({y}, {x}, binary, 1, 1, Record::StaleAlternate);
        const double below = binary ? 1.000000009 : 1.0000001;
        const double above = binary ? 1.000000011 : 1.0000003;
        const Point inside(below, 0, 0);
        const Point outside(above, 0, 0);
        check({x, inside}, {x, x}, binary, 1, 0, Record::Normal);
        check({x, outside}, {x, x}, binary, 1, 1, Record::Normal);
    }
}

TEST_F(CartesianWfcTest, InvalidRecordsFailInBothModes)
{
    const Point x(1, 0, 0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Point invalid(nan, 0, 0);
    for (const bool binary : {true, false})
    {
        check({x, x}, {x}, binary, 1, -1, Record::Normal);
        check({invalid}, {x}, binary, 1, -1, Record::Normal);
        check({x}, {invalid}, binary, 1, -1, Record::Normal);
        check({x}, {x}, binary, 1, -1, Record::WrongOrdinal);
        check({x}, {x}, binary, 1, -1, Record::Truncated);
    }
}
} // namespace

TEST_F(ReadWfcNaoTest, ReadBinaryPart)
{
    const int nbands_file = 3;
    const int nbands = 2;
    const int skip_band = 1;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients
        = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3, 2.1, 2.2, 2.3};
    ModuleBase::matrix ekb_source(1, nbands_file);
    ModuleBase::matrix wg_source(1, nbands_file);
    for (int ib = 0; ib < nbands_file; ++ib)
    {
        ekb_source(0, ib) = -0.5 + ib;
        wg_source(0, ib) = 2.0 - ib;
    }
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(binary_test_dir + "wf_nao.dat",
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       true, no_kpoints, strict_kvec,
                                       skip_band));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 1));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 2));
    EXPECT_DOUBLE_EQ(wg(0, 0), wg_source(0, 1));
    EXPECT_DOUBLE_EQ(wg(0, 1), wg_source(0, 2));
    if (my_rank == 0)
    {
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0), coefficients[nlocal]);
    }
}

TEST_F(ReadWfcNaoTest, BinaryDoesNotFallBackToText)
{
    const int nbands = 2;
    const int nlocal = 2;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients = {0.25, 0.5, 0.75, 1.0};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(binary_test_dir + "wf_nao.txt",
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     false,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_FALSE(ModuleIO::read_wfc_nao(binary_test_dir,
                                        para,
                                        psi_read,
                                        ekb,
                                        wg,
                                        ik2iktot,
                                        1,
                                        1,
                                        true, no_kpoints, strict_kvec));
}

TEST_F(ReadWfcNaoTest, RejectTruncatedBinary)
{
    const int nbands = 2;
    const int nlocal = 2;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    if (my_rank == 0)
    {
        std::ofstream ofs(binary_test_dir + "wf_nao.dat", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&nbands), sizeof(nbands));
        ofs.write(reinterpret_cast<const char*>(&nlocal), sizeof(nlocal));
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const std::vector<int> ik2iktot = {0};
    EXPECT_FALSE(ModuleIO::read_wfc_nao(binary_test_dir,
                                        para,
                                        psi_read,
                                        ekb,
                                        wg,
                                        ik2iktot,
                                        1,
                                        1,
                                        true, no_kpoints, strict_kvec));
}

TEST_F(ReadWfcNaoTest, ReadPsiDirectoryLayout)
{
    // RT-TDDFT restart with out_app_flag = 2: the snapshot lives in the
    // PSI/ subdirectory of the read-in directory and carries the one-based
    // g{step} suffix in its name.
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::string psi_dir = binary_test_dir + "PSI/";
    if (my_rank == 0)
    {
        ModuleBase::GlobalFunc::MAKE_DIR(psi_dir);
    }
    world_barrier();

    const std::vector<double> coefficients = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.6;
    ekb_source(0, 1) = 0.9;
    wg_source(0, 0) = 2.0;
    wg_source(0, 1) = 0.0;

    const int istep = 0;
    const std::vector<int> ik2iktot = {0};
    const int read_type = 2;
    const int suffix_app_flag = 2;
    // The real-valued reader builds candidate names through the gamma-only
    // branch of filename_output, so the snapshot must use the same naming.
    const bool gamma_only_for_name = true;
    const std::string snapshot = ModuleIO::filename_output(psi_dir,
                                                           "wf",
                                                           "nao",
                                                           0,
                                                           ik2iktot,
                                                           1,
                                                           1,
                                                           read_type,
                                                           suffix_app_flag,
                                                           gamma_only_for_name,
                                                           istep);
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(snapshot,
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       true, no_kpoints, strict_kvec,
                                       0,
                                       istep));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 0));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 1));
    if (my_rank == 0)
    {
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0), coefficients[0]);
    }

    // Rewriting the snapshot must replace it, not append another record.
    if (my_rank == 0)
    {
        std::ifstream ifs(snapshot.c_str(), std::ios::binary);
        ifs.seekg(0, std::ios::end);
        const std::streamoff size_after_first_write = ifs.tellg();
        ifs.close();

        ModuleIO::wfc_nao_write2file(snapshot,
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");

        std::ifstream ifs_rewritten(snapshot.c_str(), std::ios::binary);
        ifs_rewritten.seekg(0, std::ios::end);
        const std::streamoff size_after_second_write = ifs_rewritten.tellg();
        ifs_rewritten.close();
        EXPECT_EQ(size_after_second_write, size_after_first_write);

        std::remove(snapshot.c_str());
        std::remove(psi_dir.c_str());
    }
    world_barrier();
}



TEST_F(ReadWfcNaoTest, CompleteSpinPopulations)
{
    const int nbands = 4;
    const int nlocal = 2;
    const int nspin = 2;
    const std::vector<int> ik2iktot = {0, 1};
    ModuleBase::matrix energies(2, nbands);
    ModuleBase::matrix occupations(2, nbands);
    const std::vector<double> real_coefficients(nbands * nlocal, 0.25);
    const std::vector<std::complex<double>> complex_coefficients(nbands * nlocal, {0.25, 0.125});
    for (int ib = 0; ib < nbands; ++ib)
    {
        occupations(0, ib) = ib < 3 ? 1.0 : 0.0;
        occupations(1, ib) = ib < 1 ? 1.0 : 0.0;
    }
    for (bool gamma_only : {true, false})
    {
        for (bool binary : {false, true})
        {
            const int file_type = binary ? 2 : 1;
            std::vector<std::string> files;
            for (int ik = 0; ik < 2; ++ik)
            {
                const std::string file = ModuleIO::filename_output(binary_test_dir, "wf", "nao",
                    ik, ik2iktot, nspin, 2, file_type, false, gamma_only, -1);
                files.push_back(file);
                if (my_rank == 0)
                {
                    if (gamma_only)
                    {
                        ModuleIO::wfc_nao_write2file(file, real_coefficients.data(), nlocal,
                            ik, energies, occupations, binary, false, "");
                    }
                    else
                    {
                        const ModuleBase::Vector3<double> kpoint(0.25, 0.0, 0.0);
                        ModuleIO::wfc_nao_write2file_complex(file, complex_coefficients.data(), nlocal,
                            ik, kpoint, energies, occupations, binary, false, "");
                    }
                }
            }
            std::vector<double> populations;
            ASSERT_TRUE(ModuleIO::read_wfc_nao_spin_populations(binary_test_dir, 2, nspin, gamma_only, binary, my_rank, populations));
            EXPECT_DOUBLE_EQ(populations[0], 3.0);
            EXPECT_DOUBLE_EQ(populations[1], 1.0);
            if (my_rank == 0)
            {
                for (const std::string& file: files)
                {
                    std::remove(file.c_str());
                }
            }
        }
    }
}

TEST_F(ReadWfcNaoTest, CompleteGlobalKPointPopulations)
{
    const int nks = 4; // two k points per spin, independent of the reader's pool
    const int nbands = 4;
    const int nlocal = 2;
    const std::vector<int> global_indices = {0, 1, 2, 3};
    ModuleBase::matrix energies(nks, nbands);
    ModuleBase::matrix occupations(nks, nbands);
    const std::vector<std::complex<double>> coefficients(nbands * nlocal, {0.25, 0.125});
    std::vector<std::string> files;
    for (int ik = 0; ik < nks; ++ik)
    {
        for (int ib = 0; ib < nbands; ++ib)
        {
            const int occupied = ik < 2 ? 3 : 1;
            occupations(ik, ib) = ib < occupied ? 0.5 : 0.0;
        }
        const std::string file = ModuleIO::filename_output(binary_test_dir, "wf", "nao",
            ik, global_indices, 2, nks, 1, false, false, -1);
        files.push_back(file);
        if (my_rank == 0)
        {
            const ModuleBase::Vector3<double> kpoint(0.25 * ik, 0.0, 0.0);
            ModuleIO::wfc_nao_write2file_complex(file, coefficients.data(), nlocal,
                ik, kpoint, energies, occupations, false, false, "");
        }
    }
    std::vector<double> populations;
    ASSERT_TRUE(ModuleIO::read_wfc_nao_spin_populations(binary_test_dir, nks,
        2, false, false, my_rank, populations));
    EXPECT_DOUBLE_EQ(populations[0], 3.0);
    EXPECT_DOUBLE_EQ(populations[1], 1.0);
    EXPECT_FALSE(ModuleIO::read_wfc_nao_spin_populations(binary_test_dir, 0,
        2, false, false, my_rank, populations));
    if (my_rank == 0)
    {
        for (const std::string& file: files)
        {
            std::remove(file.c_str());
        }
    }
}

TEST_F(ReadWfcNaoTest, PositiveStepRejectsCumulativeFile)
{
    // A positive restart step must not fall back to the fixed-name cumulative
    // file (out_app_flag == 1): that file is always read from its first frame,
    // so accepting it would silently return step-0 data for a later step. Only
    // the step-suffixed candidates are valid for a positive istep, so reading
    // a directory that holds ONLY the cumulative file must fail.
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.5;
    ekb_source(0, 1) = 0.7;
    wg_source(0, 0) = 2.0;
    wg_source(0, 1) = 0.0;

    const std::vector<int> ik2iktot = {0};
    const int read_type = 2;
    const int append_app_flag = 1; // fixed name without the step suffix
    const bool gamma_only_for_name = true;
    const std::string cumulative = ModuleIO::filename_output(binary_test_dir,
                                                             "wf",
                                                             "nao",
                                                             0,
                                                             ik2iktot,
                                                             1,
                                                             1,
                                                             read_type,
                                                             append_app_flag,
                                                             gamma_only_for_name,
                                                             -1);
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(cumulative,
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const int restart_istep = 5; // positive restart step: no step-suffixed file exists
    EXPECT_FALSE(ModuleIO::read_wfc_nao(binary_test_dir,
                                        para,
                                        psi_read,
                                        ekb,
                                        wg,
                                        ik2iktot,
                                        1,
                                        1,
                                        true, no_kpoints, strict_kvec,
                                        0,
                                        restart_istep));
    if (my_rank == 0)
    {
        std::remove(cumulative.c_str());
    }
    world_barrier();
}

TEST_F(ReadWfcNaoTest, ZeroStepFallsBackToCumulativeFile)
{
    // Ordinary first-frame initialization (istep == 0, e.g. non-restart TDDFT)
    // must fall back to the append-mode fixed-name file when no step-suffixed
    // snapshot exists. The cumulative file holds the first frame only, which is
    // exactly what step-zero initialization expects.
    const int nbands = 2;
    const int nlocal = 3;
    Parallel_Orbitals para;
    initialize_parallel_orbitals(para, nlocal, nbands);

    const std::vector<double> coefficients = {0.1, 0.2, 0.3, 1.1, 1.2, 1.3};
    ModuleBase::matrix ekb_source(1, nbands);
    ModuleBase::matrix wg_source(1, nbands);
    ekb_source(0, 0) = -0.5;
    ekb_source(0, 1) = 0.7;
    wg_source(0, 0) = 2.0;
    wg_source(0, 1) = 0.0;

    const std::vector<int> ik2iktot = {0};
    const int read_type = 2;
    const int append_app_flag = 1; // fixed name without the step suffix
    const bool gamma_only_for_name = true;
    const std::string cumulative = ModuleIO::filename_output(binary_test_dir,
                                                             "wf",
                                                             "nao",
                                                             0,
                                                             ik2iktot,
                                                             1,
                                                             1,
                                                             read_type,
                                                             append_app_flag,
                                                             gamma_only_for_name,
                                                             -1);
    if (my_rank == 0)
    {
        ModuleIO::wfc_nao_write2file(cumulative,
                                     coefficients.data(),
                                     nlocal,
                                     0,
                                     ekb_source,
                                     wg_source,
                                     true,
                                     false,
                                     "");
    }
    world_barrier();

    psi::Psi<double> psi_read;
    ModuleBase::matrix ekb(1, nbands);
    ModuleBase::matrix wg(1, nbands);
    const int init_istep = 0; // ordinary first-frame initialization
    EXPECT_TRUE(ModuleIO::read_wfc_nao(binary_test_dir,
                                       para,
                                       psi_read,
                                       ekb,
                                       wg,
                                       ik2iktot,
                                       1,
                                       1,
                                       true, no_kpoints, strict_kvec,
                                       0,
                                       init_istep));
    EXPECT_DOUBLE_EQ(ekb(0, 0), ekb_source(0, 0));
    EXPECT_DOUBLE_EQ(ekb(0, 1), ekb_source(0, 1));
    if (my_rank == 0)
    {
        EXPECT_DOUBLE_EQ(psi_read(0, 0, 0), coefficients[0]);
    }

    if (my_rank == 0)
    {
        std::remove(cumulative.c_str());
    }
    world_barrier();
}

#ifdef __MPI
int main(int argc, char** argv)
{
    GlobalV::MY_RANK = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &GlobalV::NPROC);
    MPI_Comm_rank(MPI_COMM_WORLD, &GlobalV::MY_RANK);

    testing::InitGoogleTest(&argc, argv);
    ::testing::TestEventListeners& listeners = ::testing::UnitTest::GetInstance()->listeners();

    if (GlobalV::MY_RANK != 0) {
        delete listeners.Release(listeners.default_result_printer());
    }

    int result = RUN_ALL_TESTS();
    MPI_Bcast(&result, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (GlobalV::MY_RANK == 0 && result != 0)
    {
        std::cout << "ERROR:some tests are not passed" << std::endl;
	}

    MPI_Finalize();
    return result;
}
#endif
