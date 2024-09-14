/*
 * This file is part of the Simutrans project under the Artistic License.
 * (see LICENSE.txt)
 */

#include "simgraph.h"

#include "font.h"

#include "../dataobj/environment.h"
#include "../dataobj/translator.h"
#include "../descriptor/image.h"
#include "../gui/simwin.h"
#include "../io/raw_image.h"
#include "../macros.h"
#include "../obj/roadsign.h"
#include "../pathes.h"
#include "../simconst.h"
#include "../simdebug.h"
#include "../simmem.h"
#include "../simticker.h"
#include "../simtypes.h"
#include "../sys/simsys.h"
#include "../utils/simstring.h"
#include "../utils/unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <deque>
#include <atomic>

#include <GL/glew.h>
#include <GL/gl.h>



#ifdef MULTI_THREAD
//#error simgraphgl does not support MULTI_THREAD drawing
#endif
// to pass the extra clipnum when not needed use this
#ifdef MULTI_THREAD
#define CLIPNUM_IGNORE , 0
#else
#define CLIPNUM_IGNORE
#endif

static pthread_t simgraph_main_thread;



#ifdef USE_SOFTPOINTER
#error SOFTPOINTER not supported
#endif
static int standard_pointer = -1;

namespace simgraphgl {

template <typename T> struct GLcolor { T r,g,b,a; };
typedef GLcolor<GLfloat> GLcolorf;

template <typename T> struct GLvec4
{
	union
	{
		struct { T r,g,b,a; };
		struct { T s,t,u,v; };
		struct { T x,y,z,w; };
		GLcolor<T> glcolor;
	};
};
template <typename T> struct GLvec3
{
	union
	{
		struct { T r,g,b; };
		struct { T s,t,u; };
		struct { T x,y,z; };
	};
};
template <typename T> struct GLvec2
{
	union
	{
		struct { T r,g; };
		struct { T b,a; };
		struct { T s,t; };
		struct { T u,v; };
		struct { T x,y; };
		struct { T z,w; };
	};
};
typedef GLvec4<GLfloat> GLvec4f;
typedef GLvec3<GLshort> GLvec3s;
typedef GLvec2<GLfloat> GLvec2f;
typedef GLvec2<GLshort> GLvec2s;

}

static void build_stencil_for(std::vector<simgraphgl::GLvec2s> &vertices,
                              int _x0, int _y0, int _x1, int _y1,
                              int min_x, int min_y, int max_x, int max_y);

namespace simgraphgl {
class clip_line_t {
private:
	// line from (x0,y0) to (x1 y1)
	// clip (do not draw) everything right from the ray (x0,y0)->(x1,y1)
	// pixels on the ray are not drawn
	// (not_convex) if y0>=y1 then clip along the path (x0,-inf)->(x0,y0)->(x1,y1)
	// (not_convex) if y0<y1  then clip along the path (x0,y0)->(x1,y1)->(x1,+inf)
	scr_coord_val x0, y0;
	scr_coord_val x1, y1_nc;
	//bottom most bit of y1 is non_convex bit. the original y1 is restored by
	//integer division by 2(an arithmetic shift). since this structure is copied a lot,
	//this optimization is worth it.
	enum {
		non_convex_mask = 1
	};

public:
	bool operator ==(clip_line_t const &oth) const
	{
		//clip_dimension is fully packed and multiples of 2*4 bytes so we use
		//std::size_t sized chunks of the actual struct to compare
		std::size_t const *ap = (std::size_t const *) & x0;
		std::size_t const *bp = (std::size_t const *) & oth.x0;
		for(  unsigned i = 0; i < sizeof(scr_coord_val) * 4 / sizeof(std::size_t); i++  ) {
			if(  ap[i] != bp[i]  ) {
				return false;
			}
		}

		return true;
	}
	bool operator !=(clip_line_t const &oth) const
	{
		return ! (*this == oth);
	}
	std::size_t hash() const {
		std::size_t const *kp = (std::size_t const *)&x0;
		std::size_t h = 0;
		for(  unsigned i = 0;
		                i < sizeof(scr_coord_val) * 4 / sizeof(std::size_t);
		                i++  ) {
			h = ( h * 8 ) + ( h >> 20 );
			h += kp[i];
		}
		return h;
	}

	void clip_from_to(scr_coord_val x0_, scr_coord_val y0_, scr_coord_val x1_, scr_coord_val y1_, bool non_convex_)
	{
		x0 = x0_;
		x1 = x1_;
		y0 = y0_;
		y1_nc = y1_ * 2;
		if(  non_convex_  ) {
			y1_nc |= non_convex_mask;
		}
		else {
			y1_nc &= ~ non_convex_mask;
		}
	}

	void build_stencil(std::vector<GLvec2s> &vertices,
	                   scr_coord_val min_x, scr_coord_val min_y, scr_coord_val max_x, scr_coord_val max_y) const
	{
		scr_coord_val y1 = (y1_nc & ~non_convex_mask) / 2;
		if(  y1_nc & non_convex_mask  ) {
			if(  y1 < y0  ) {
				build_stencil_for( vertices,
				                   x0, y0,
				                   x1, y1,
				                   min_x, y1,
				                   max_x, max_y);
				if(  min_y < y1  ) {
					build_stencil_for( vertices,
					                   x1,y1,
					                   x1, min_y,
					                   min_x, min_y,
					                   max_x, y1);
				}
			}
			else {
				if(  min_y < y0  ) {
					build_stencil_for( vertices,
					                   x0, min_y,
					                   x0, y0,
					                   min_x, min_y,
					                   max_x, y0);
				}
				build_stencil_for( vertices,
				                   x0, y0,
				                   x1, y1,
				                   min_x, y0,
				                   max_x, max_y);
			}
		}
		else {
			build_stencil_for( vertices,
			                   x0, y0,
			                   x1, y1,
			                   min_x, min_y,
			                   max_x, max_y);
		}
	}
};

#define MAX_POLY_CLIPS 6

bool operator==(clip_dimension const &a, clip_dimension const &b)
{
	//clip_dimension is fully packed and multiples of 2*4 bytes so we use
	//std::size_t sized chunks of the actual struct to compare
	std::size_t const *ap = (std::size_t const *)&a;
	std::size_t const *bp = (std::size_t const *)&b;
	for(  unsigned i = 0;
	                i < sizeof(clip_dimension) / sizeof(std::size_t);
	                i++  ) {
		if(  ap[i] != bp[i]  ) {
			return false;
		}
	}
	return true;
}

bool operator!=(clip_dimension const &a, clip_dimension const &b)
{
	return !(a == b);
}

struct constant_clipping_info_t {
	clip_line_t poly_clips[MAX_POLY_CLIPS];
	uint8 poly_active;
	bool operator==(constant_clipping_info_t const &b) const
	{
		if(  poly_active != b.poly_active  ) {
			return false;
		}
		if(  poly_active != 0  ) {
			for(  int i = 0;  i < MAX_POLY_CLIPS;  i++  ) {
				bool inactive_a = (poly_active & (1 << i)) != 0;
				if(  inactive_a  ) {
					continue;
				}
				if(  poly_clips[i] != b.poly_clips[i]  ) {
					return false;
				}
			}
		}
		return true;
	}
	bool operator!=(constant_clipping_info_t const &b) const
	{
		return !( *this == b );
	}
};

MSVC_ALIGN(64) struct clipping_info_t {
	// current clipping rectangle
	clip_dimension clip_rect;
	// clipping rectangle to be swapped by display_clip_wh_toggle
	clip_dimension clip_rect_swap;
	bool swap_active;
	// poly clipping variables
	int number_of_clips;
	uint8 active_ribi;
	uint8 clip_ribi[MAX_POLY_CLIPS];
	clip_line_t poly_clips[MAX_POLY_CLIPS];
	operator constant_clipping_info_t() const
	{
		constant_clipping_info_t t;
		t.poly_active = 0;
		for(  int i = 0;  i < MAX_POLY_CLIPS;  i++  ) {
			if(  i < number_of_clips &&
			                ( clip_ribi[i] & active_ribi ) != 0  ) {
				t.poly_active |= 1 << i;
				t.poly_clips[i] = poly_clips[i];
			}
		}
		return t;
	}
} GCC_ALIGN(64); // aligned to separate cachelines

#ifdef MULTI_THREAD
#define MUTEX_LOCK(m) pthread_mutex_lock( &m )
#define MUTEX_UNLOCK(m) pthread_mutex_unlock( &m )
#else
#define MUTEX_LOCK(mutex) (void)0
#define MUTEX_UNLOCK(m) (void)0
#endif

#ifdef MULTI_THREAD
struct TextureAtlas_Texname {
	GLuint gltex = 0;
	unsigned char page = 0;
	unsigned char atlas = 0;
	unsigned char valid = 0;
	bool operator==(TextureAtlas_Texname const &o) const
	{
		if(  !valid && !o.valid  ) {
			return true;
		}
		if(  valid != o.valid  ) {
			return false;
		}
		return atlas == o.atlas && page == o.page; //the gltex is just along for the ride. primary key is atlas:page, but texnames are not compared between atlases
	}
	bool operator!=(TextureAtlas_Texname const &o) const
	{
		return !operator==( o );
	}
	bool sane() const;
};
static bool isValidTexname(TextureAtlas_Texname const &name)
{
	return name.valid != 0;
}
static TextureAtlas_Texname invalidTexname()
{
	return TextureAtlas_Texname();
}
#define gltexFromTexname(name) ((name).gltex)

#else
typedef GLuint TextureAtlas_Texname;
static bool isValidTexname(TextureAtlas_Texname const & name) {
	return name != 0;
}
static TextureAtlas_Texname invalidTexname() {
	return TextureAtlas_Texname( 0 );
}
#define gltexFromTexname(name) (name)
#endif

template<typename Key>
class TiledTextureAtlas
{
private:
#ifdef MULTI_THREAD
	pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
#endif
	struct TileInfo
	{
		TextureAtlas_Texname texture;
		GLfloat x, y, w, h;
		GLuint tex_x, tex_y, tex_w, tex_h;
	};
	struct TilePageInfo
	{
		//this structure stores information about a texture page.
		//gl handle, size, unused/free space.
		//space is only allocated, never given back(freed)
		TextureAtlas_Texname texture;
		GLuint width, height;
		std::deque<TileInfo> freetiles;
		TilePageInfo(TextureAtlas_Texname texture,
		             GLuint width,
		             GLuint height)
			: texture( texture )
			, width( width )
			, height( height )
		{
			TileInfo ti;
			ti.texture = texture;
			ti.x = 0;
			ti.y = 0;
			ti.w = 1.0;
			ti.h = 1.0;
			ti.tex_x = 0;
			ti.tex_y = 0;
			ti.tex_w = width;
			ti.tex_h = height;
			freetiles.emplace_back( ti );
		}
		bool findFreeTile(GLuint min_w, GLuint min_h, TileInfo &ti)
		{
			auto best = freetiles.end();
			for(  auto it = freetiles.begin();
			                it != freetiles.end(); it++  ) {
				if(  min_w > it->tex_w || min_h > it->tex_h  ) {
					continue;
				}
				if(  best != freetiles.end() &&
				                best->tex_w * best->tex_h <=
				                it->tex_w * it->tex_h  ) {
					continue;
				}
				best = it;
			}
			if(  best != freetiles.end()  ) {
				if(  best->tex_w == min_w && best->tex_h == min_h  ) {
					ti = *best;
					ti.x = ti.tex_x * 1.0f / width;
					ti.y = ti.tex_y * 1.0f / height;
					ti.w = ti.tex_w * 1.0f / width;
					ti.h = ti.tex_h * 1.0f / height;
					freetiles.erase( best );
					return true;
				}
				if(  best->tex_w == min_w  ) {
					TileInfo ti0, ti1;
					ti0 = *best;
					ti1 = *best;
					ti0.tex_h = min_h;
					ti1.tex_h -= min_h;
					ti1.tex_y += min_h;
					ti = ti0;
					ti.x = ti.tex_x * 1.0f / width;
					ti.y = ti.tex_y * 1.0f / height;
					ti.w = ti.tex_w * 1.0f / width;
					ti.h = ti.tex_h * 1.0f / height;
					freetiles.erase( best );
					freetiles.emplace_back( ti1 );
					return true;
				}
				if(  best->tex_h == min_h  ) {
					TileInfo ti0, ti1;
					ti0 = *best;
					ti1 = *best;
					ti0.tex_w = min_w;
					ti1.tex_w -= min_w;
					ti1.tex_x += min_w;
					ti = ti0;
					ti.x = ti.tex_x * 1.0f / width;
					ti.y = ti.tex_y * 1.0f / height;
					ti.w = ti.tex_w * 1.0f / width;
					ti.h = ti.tex_h * 1.0f / height;
					freetiles.erase( best );
					freetiles.emplace_back( ti1 );
					return true;
				}
				TileInfo ti0, ti1, ti2;
				ti0 = *best;
				ti1 = *best;
				ti2 = *best;
				//split it.
				ti0.tex_w = min_w;
				ti1.tex_w -= min_w;
				ti1.tex_x += min_w;
				ti0.tex_h = min_h;
				ti1.tex_h = min_h;
				ti2.tex_h -= min_h;
				ti2.tex_y += min_h;

				ti = ti0;
				ti.x = ti.tex_x * 1.0f / width;
				ti.y = ti.tex_y * 1.0f / height;
				ti.w = ti.tex_w * 1.0f / width;
				ti.h = ti.tex_h * 1.0f / height;
				freetiles.erase( best );
				freetiles.emplace_back( ti1 );
				freetiles.emplace_back( ti2 );
				return true;
			}
			return false;
		}
		void cleanup()
		{
			//TODO need a better structure to store free space
			//requirements:
			//* fast searchability for a block of a given minimum size
			//* searchability should be guided in a way to optimize
			//    space usage
			//* fast space allocation(no deallocation needed!)


			//we could use some kind of quadmap to organize free
			//space. that way, the free space would be
			//kind of easy to navigate left/right to check if a
			//given node may have enough space to the sides to accomodate
			//a given allocation.

			//from point of view of finding the space, a 2d index
			//over all the _possible_ size combinations from
			//every position would be ideal.
			//pretty sure that would be expensive during removal
			//of space. (which always go hand in hand!)
		}
	};
	struct UploadInfo
	{
		unsigned char page;
		unsigned int tex_x;
		unsigned int tex_y;
		scr_coord_val w;
		scr_coord_val h;
		scr_coord_val pitch;
		uint8_t align;
		GLenum format;
		GLenum type;
		std::vector<char> data;
	};

	std::unordered_map<Key, TileInfo> tiletex;
	std::vector<TilePageInfo> tilepage;
	GLint tex_internalformat;
	GLenum tex_format;
	GLenum tex_type;
	GLsizei tex_width;
	GLsizei tex_height;
	uint8_t atlasid;
#ifdef MULTI_THREAD
public:
	bool need_gen_tex = false;
private:
	std::vector<UploadInfo> uploads;
#endif

	void genTex(TextureAtlas_Texname &texname)
	{
		assert( simgraph_main_thread == pthread_self() );
		glGenTextures( 1, &gltexFromTexname( texname ) );
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( texname ) );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S,
		                 GL_CLAMP_TO_EDGE );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T,
		                 GL_CLAMP_TO_EDGE );
		glTexImage2D( GL_TEXTURE_2D, 0, tex_internalformat,
		              tex_width, tex_height, 0,
		              tex_format, tex_type,
		              NULL );
	}

public:
	TiledTextureAtlas(GLint tex_internalformat,
	                  GLenum tex_format,
	                  GLsizei tex_width,
	                  GLsizei tex_height,
	                  GLenum tex_type,
	                  uint8_t atlasid)
		: tex_internalformat( tex_internalformat )
		, tex_format( tex_format )
		, tex_type( tex_type )
		, tex_width( tex_width )
		, tex_height( tex_height )
		, atlasid( atlasid )
	{
	}
	/** Change page texture size
	 *
	 * Only affects newly created pages
	 */
	void setTextureSize(GLsizei tex_width, GLsizei tex_height)
	{
		MUTEX_LOCK( mutex );

		this->tex_width = tex_width;
		this->tex_height = tex_height;

		MUTEX_UNLOCK( mutex );
	}
	TextureAtlas_Texname getTexture( Key k,
	                                 GLfloat &x, GLfloat &y,
	                                 GLfloat &w, GLfloat &h )
	{
		MUTEX_LOCK( mutex );

		auto it = tiletex.find( k );
		if(  it != tiletex.end()  ) {
			x = it->second.x;
			y = it->second.y;
			w = it->second.w;
			h = it->second.h;

			MUTEX_UNLOCK( mutex );

			return it->second.texture;
		}
		x = 0;
		y = 0;
		w = 0;
		h = 0;

		MUTEX_UNLOCK( mutex );

		return invalidTexname();
	}
	void cleanupPages()
	{
		MUTEX_LOCK( mutex );

		for(  auto &el : tilepage  ) {
			el.cleanup();
		}

		MUTEX_UNLOCK( mutex );
	}
	void destroyTexture_locked(Key k)
	{
		auto it = tiletex.find( k );
		if(  it != tiletex.end()  ) {
			TextureAtlas_Texname tex = it->second.texture;
			for(  auto &el : tilepage  ) {
				if(  el.texture == tex  ) {
					el.freetiles.emplace_back( it->second );
					break;
				}
			}
			tiletex.erase( it );
		}
	}
	void destroyTexture(Key k, bool runcleanup = true)
	{
		MUTEX_LOCK( mutex );

		destroyTexture_locked( k );

		MUTEX_UNLOCK( mutex );

		if(  runcleanup  ) {
			cleanupPages();
		}
	}

	TextureAtlas_Texname createTexture(Key k,
	                                   unsigned int width,
	                                   unsigned int height,
	                                   unsigned int &tex_x,
	                                   unsigned int &tex_y,
	                                   GLfloat &tcx, GLfloat &tcy,
	                                   GLfloat &tcw, GLfloat &tch)
	{
		MUTEX_LOCK( mutex );

		auto it = tiletex.find( k );
		if(  it != tiletex.end()  ) {
			if(  width == it->second.tex_w &&
			                height == it->second.tex_h  ) {
				tex_x = it->second.tex_x;
				tex_y = it->second.tex_y;
				tcx = it->second.x;
				tcy = it->second.y;
				tcw = it->second.w;
				tch = it->second.h;
				TextureAtlas_Texname texname = it->second.texture;

				MUTEX_UNLOCK( mutex );

				return texname;
			}
			destroyTexture_locked(k);
		}

		if(  (int)width > tex_width || (int)height > tex_height  ) {

			MUTEX_UNLOCK( mutex );

			return invalidTexname();
		}

		TileInfo ci;
		bool found = false;
		//check if we have space in the current charpage
		for(  auto &el : tilepage  ) {
			if(  el.findFreeTile( width, height, ci )  ) {
				tiletex[k] = ci;
				found = true;
			}
		}
		if(  !found  ) {
			TextureAtlas_Texname texname;
#ifdef MULTI_THREAD
			texname.valid = 1;
			texname.page = tilepage.size();
			texname.atlas = atlasid;
			if(  simgraph_main_thread == pthread_self() && false  ) {
				genTex( texname );
			}
			else {
				gltexFromTexname( texname ) = 0;
				need_gen_tex = true;
			}
#else
			genTex( texname );
#endif
			tilepage.emplace_back( texname, tex_width, tex_height );

			if(  tilepage.back().findFreeTile( width, height, ci )  ) {
				tiletex[k] = ci;
				found = true;
			}
		}

		tex_x = ci.tex_x;
		tex_y = ci.tex_y;

		/*
		glBindTexture(GL_TEXTURE_2D,texname);

		//now upload the array
		const uint8 tmp_pitch = 12;
		glPixelStorei(GL_UNPACK_ROW_LENGTH, tmp_pitch);
		glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
		glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
		glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);

		//format and type can be chosen freely from the compatible values
		glTexSubImage2D(GL_TEXTURE_2D,0,
		                tex_x, tex_y,
		                width,height,GL_ALPHA,GL_UNSIGNED_BYTE,
		                tmp);
		*/

		tcx = ci.x;
		tcy = ci.y;
		tcw = ci.w;
		tch = ci.h;
		TextureAtlas_Texname texname = ci.texture;

		MUTEX_UNLOCK( mutex );

		return texname;
	}
	void clear()
	{
		MUTEX_LOCK( mutex );

		assert( simgraph_main_thread == pthread_self() );
		for(  auto &page : tilepage  ) {
			glDeleteTextures( 1, &gltexFromTexname( page.texture ) );
		}
		tiletex.clear();
		tilepage.clear();

		MUTEX_UNLOCK( mutex );
	}

	void doUpload( TextureAtlas_Texname const &tex,
	               unsigned int tex_x, unsigned int tex_y,
	               scr_coord_val w, scr_coord_val h,
	               scr_coord_val pitch, uint8_t align,
	               GLenum format, GLenum type,
	               void const *data )
	{
		assert( gltexFromTexname( tex ) != 0 );
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( tex ) );

		glPixelStorei( GL_UNPACK_ROW_LENGTH, pitch );
		glPixelStorei( GL_UNPACK_ALIGNMENT, align );
		glPixelStorei( GL_UNPACK_SKIP_PIXELS, 0 );
		glPixelStorei( GL_UNPACK_SKIP_ROWS, 0 );

		glTexSubImage2D( GL_TEXTURE_2D, 0,
		                 tex_x, tex_y,
		                 w, h, format, type,
		                 data );
	}

#ifdef MULTI_THREAD
	void deferUpload( TextureAtlas_Texname const &tex,
	                  unsigned int tex_x, unsigned int tex_y,
	                  scr_coord_val w, scr_coord_val h,
	                  scr_coord_val pitch, uint8_t align,
	                  GLenum format, GLenum type,
	                  void const *data, size_t size )
	{
		UploadInfo i;
		i.page = tex.page;
		i.tex_x = tex_x;
		i.tex_y = tex_y;
		i.w = w;
		i.h = h;
		i.pitch = pitch;
		i.align = align;
		i.format = format;
		i.type = type;
		i.data.resize( size );
		memcpy( i.data.data(), data, size );
		MUTEX_LOCK( mutex );
		uploads.emplace_back( std::move( i ) );
		MUTEX_UNLOCK( mutex );
	}

	void deferUpload( TextureAtlas_Texname const &tex,
	                  unsigned int tex_x, unsigned int tex_y,
	                  scr_coord_val w, scr_coord_val h,
	                  scr_coord_val pitch, uint8_t align,
	                  GLenum format, GLenum type,
	                  std::vector<char> &&data )
	{
		UploadInfo i;
		i.page = tex.page;
		i.tex_x = tex_x;
		i.tex_y = tex_y;
		i.w = w;
		i.h = h;
		i.pitch = pitch;
		i.align = align;
		i.format = format;
		i.type = type;
		i.data = std::move( data );
		MUTEX_LOCK( mutex );
		uploads.emplace_back( std::move( i ) );
		MUTEX_UNLOCK( mutex );
	}

	void uploadUploads()
	{
		assert( simgraph_main_thread == pthread_self() );
		MUTEX_LOCK( mutex );
		for(  auto &el : uploads  ) {
			doUpload( tilepage[el.page].texture, el.tex_x, el.tex_y, el.w, el.h,
			          el.pitch, el.align, el.format, el.type,
			          el.data.data() );
		}
		uploads.clear();
		MUTEX_UNLOCK( mutex );
	}

	bool realizeTexPages() {
		if(  !need_gen_tex  ) {
			return false;
		}
		for(  auto &page : tilepage  ) {
			if(  gltexFromTexname( page.texture ) == 0  ) {
				genTex( page.texture );
				assert( gltexFromTexname( page.texture ) != 0 );
				for(  auto &ft : page.freetiles  ) {
					ft.texture = page.texture;
				}
			}
		}
		for(  auto &el : tiletex  ) {
			if(  gltexFromTexname( el.second.texture ) == 0  ) {
				gltexFromTexname( el.second.texture ) = gltexFromTexname( tilepage[el.second.texture.page].texture );
			}
		}

		need_gen_tex = false;

		return true;
	}

	void updateTexname(TextureAtlas_Texname &tex)
	{
		if(  tex.atlas != atlasid  ) {
			return;
		}
		gltexFromTexname( tex ) = gltexFromTexname( tilepage[tex.page].texture );
	}
#endif

	void uploadTextureData(TextureAtlas_Texname const &tex,
	                       unsigned int tex_x, unsigned int tex_y,
	                       scr_coord_val w, scr_coord_val h,
	                       scr_coord_val pitch, uint8_t align,
	                       GLenum format, GLenum type,
	                       void const *data, size_t size)
	{
#ifndef MULTI_THREAD
		(void)size;
#endif
#ifdef MULTI_THREAD
		assert( tex.atlas == atlasid );
		if(  simgraph_main_thread == pthread_self() && false  ) {
#endif
			doUpload( tex, tex_x, tex_y, w, h, pitch, align, format, type, data );
#ifdef MULTI_THREAD
		}
		else {
			deferUpload( tex, tex_x, tex_y, w, h, pitch, align, format, type, data, size );
		}
#endif
	}

	void uploadTextureData(TextureAtlas_Texname const &tex,
	                       unsigned int tex_x, unsigned int tex_y,
	                       scr_coord_val w, scr_coord_val h,
	                       scr_coord_val pitch, uint8_t align,
	                       GLenum format, GLenum type,
	                       std::vector<char> &&data)
	{
#ifdef MULTI_THREAD
		assert( tex.atlas == atlasid );
		if(  simgraph_main_thread == pthread_self() && false  ) {
#endif
			doUpload( tex, tex_x, tex_y, w, h, pitch, align, format, type, data.data() );
#ifdef MULTI_THREAD
		}
		else {
			deferUpload( tex, tex_x, tex_y, w, h, pitch, align, format, type, std::move( data ) );
		}
#endif
	}

	void dumpDebug() const
	{
		printf( "<TiledTextureAtlasDump>\n" );

		printf( "  <TileTex>\n" );
		for(  auto &tt : tiletex  ) {
			printf( "    <TileTexEntry>\n" );
			printf( "      <Key value=\"%lld\" />\n", ( long long unsigned int )tt.first );
			printf( "      <TileInfo>\n" );
#ifdef MULTI_THREAD
			printf( "        <Texture>\n" );
			printf( "          <GLTex value=\"%d\" />\n", gltexFromTexname( tt.second.texture ) );
			printf( "          <Page value=\"%d\" />\n", tt.second.texture.page );
			printf( "          <Atlas value=\"%d\" />\n", tt.second.texture.atlas );
			printf( "          <Valid value=\"%d\" />\n", tt.second.texture.valid );
			printf( "        </Texture>\n" );
#else
			printf( "        <Texture value=\"%d\" />\n", tt.second.texture );
#endif
			printf( "        <X value=\"%g\" />\n", tt.second.x );
			printf( "        <Y value=\"%g\" />\n", tt.second.y );
			printf( "        <W value=\"%g\" />\n", tt.second.w );
			printf( "        <H value=\"%g\" />\n", tt.second.h );
			printf( "        <TexX value=\"%d\" />\n", tt.second.tex_x );
			printf( "        <TexY value=\"%d\" />\n", tt.second.tex_y );
			printf( "        <TexW value=\"%d\" />\n", tt.second.tex_w );
			printf( "        <TexH value=\"%d\" />\n", tt.second.tex_h );
			printf( "      </TileInfo>\n" );
			printf( "    </TileTexEntry>\n" );
		}
		printf( "  </TileTex>\n" );

		printf( "  <TilePage>\n" );
		for(  auto &tp : tilepage  ) {
			printf( "    <TilePageInfo>\n" );
#ifdef MULTI_THREAD
			printf( "      <Texture>\n" );
			printf( "        <GLTex value=\"%d\" />\n", gltexFromTexname( tp.texture ) );
			printf( "        <Page value=\"%d\" />\n", tp.texture.page );
			printf( "        <Atlas value=\"%d\" />\n", tp.texture.atlas );
			printf( "        <Valid value=\"%d\" />\n", tp.texture.valid );
			printf( "      </Texture>\n" );
#else
			printf( "      <Texture value=\"%d\" />\n", tp.texture );
#endif
			printf( "      <Width value=\"%d\" />\n", tp.width );
			printf( "      <Height value=\"%d\" />\n", tp.height );
			printf( "      <FreeTiles>\n" );
			for(  auto &ft : tp.freetiles  ) {
				printf( "        <TileInfo>\n" );
#ifdef MULTI_THREAD
				printf( "          <Texture>\n" );
				printf( "            <GLTex value=\"%d\" />\n", gltexFromTexname( ft.texture ) );
				printf( "            <Page value=\"%d\" />\n", ft.texture.page );
				printf( "            <Atlas value=\"%d\" />\n", ft.texture.atlas );
				printf( "            <Valid value=\"%d\" />\n", ft.texture.valid );
				printf( "          </Texture>\n" );
#else
				printf( "          <Texture value=\"%d\" />\n", ft.texture );
#endif
				printf( "          <X value=\"%g\" />\n", ft.x );
				printf( "          <Y value=\"%g\" />\n", ft.y );
				printf( "          <W value=\"%g\" />\n", ft.w );
				printf( "          <H value=\"%g\" />\n", ft.h );
				printf( "          <TexX value=\"%d\" />\n", ft.tex_x );
				printf( "          <TexY value=\"%d\" />\n", ft.tex_y );
				printf( "          <TexW value=\"%d\" />\n", ft.tex_w );
				printf( "          <TexH value=\"%d\" />\n", ft.tex_h );
				printf( "        </TileInfo>\n" );
			}
			printf( "      </FreeTiles>\n" );
			printf( "    </TilePageInfo>\n" );
		}
		printf( "  </TilePage>\n" );

		printf( "  <TexInternalFormat value=\"%d\" />\n", tex_internalformat );
		printf( "  <TexFormat value=\"%d\" />\n", tex_format );
		printf( "  <TexType value=\"%d\" />\n", tex_type );
		printf( "  <TexWidth value=\"%d\" />\n", tex_width );
		printf( "  <TexHeight value=\"%d\" />\n", tex_height );
		printf( "  <AtlasID value=\"%d\" />\n", atlasid );
#ifdef MULTI_THREAD
		printf( "  <NeedGenTex value=\"%s\" />\n", need_gen_tex ? "true" : "false" );
		printf( "  <Uploads>\n" );
		for(  auto &u : uploads  ) {
			printf( "    <UploadInfo>\n" );
			printf( "      <Page value=\"%d\" />\n", u.page );
			printf( "      <TexX value=\"%d\" />\n", u.tex_x );
			printf( "      <TexY value=\"%d\" />\n", u.tex_y );
			printf( "      <W value=\"%d\" />\n", u.w );
			printf( "      <H value=\"%d\" />\n", u.h );
			printf( "      <Pitch value=\"%d\" />\n", u.pitch );
			printf( "      <Align value=\"%d\" />\n", u.align );
			printf( "      <Format value=\"%d\" />\n", u.format );
			printf( "      <Type value=\"%d\" />\n", u.type );
			printf( "      <Data size=\"%zu\" />\n", u.data.size() );
			printf( "    </UploadInfo>\n" );
		}
		printf( "  </Uploads>\n" );
#endif

		printf( "</TiledTextureAtlasDump>\n" );
	}

};

template<typename Key>
class UntiledTextureAtlas
{
private:
#ifdef MULTI_THREAD
	pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
#endif
	struct UploadInfo
	{
		unsigned char page;
		scr_coord_val w;
		scr_coord_val h;
		scr_coord_val pitch;
		uint8_t align;
		GLenum internalformat;
		GLenum format;
		GLenum type;
		std::vector<char> data;
	};

	std::unordered_map<Key, unsigned char> tiletex;
	std::vector<TextureAtlas_Texname> tilepage;
	std::vector<GLuint> unused_gltex;
	uint8_t atlasid;
#ifdef MULTI_THREAD
public:
	bool need_gen_tex = false;
private:
	std::vector<UploadInfo> uploads;
#endif

	void genTex(TextureAtlas_Texname &texname)
	{
		assert( simgraph_main_thread == pthread_self() );
		if(  unused_gltex.size() > 0  ) {
			gltexFromTexname( texname ) = unused_gltex.back();
			unused_gltex.pop_back();
		}
		else {
			glGenTextures( 1, &gltexFromTexname( texname ) );
		}
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( texname ) );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S,
		                 GL_CLAMP_TO_EDGE );
		glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T,
		                 GL_CLAMP_TO_EDGE );
	}

public:
	UntiledTextureAtlas(uint8_t atlasid)
		: atlasid( atlasid )
	{
	}
	TextureAtlas_Texname getTexture(Key k)
	{
		MUTEX_LOCK( mutex );

		auto it = tiletex.find( k );
		if(  it != tiletex.end()  ) {
			MUTEX_UNLOCK( mutex );

			return tilepage[it->second];
		}

		MUTEX_UNLOCK( mutex );

		return invalidTexname();
	}
	void destroyTexture(Key k)
	{
		MUTEX_LOCK( mutex );

		auto it = tiletex.find( k );
		if(  it != tiletex.end()  ) {
			TextureAtlas_Texname tex = it->second.texture;
			unused_gltex.emplace_back( gltexFromTexname( tex ) );
			tiletex.erase( it );
		}

		MUTEX_UNLOCK( mutex );
	}
	TextureAtlas_Texname createTexture(Key k)
	{
		MUTEX_LOCK( mutex );

		auto it = tiletex.find( k );
		if(  it != tiletex.end()  ) {
			TextureAtlas_Texname texname = tilepage[it->second];

			MUTEX_UNLOCK( mutex );

			return texname;
		}

		TextureAtlas_Texname texname;
#ifdef MULTI_THREAD
		texname.valid = 1;
		texname.page = tilepage.size();
		texname.atlas = atlasid;
		if(  simgraph_main_thread == pthread_self() && false  ) {
			genTex( texname );
		}
		else {
			gltexFromTexname( texname ) = 0;
			need_gen_tex = true;
		}
#else
		genTex( texname );
#endif

		tiletex[k] = tilepage.size();

		tilepage.emplace_back( texname );

		MUTEX_UNLOCK( mutex );

		return texname;
	}
	void clear()
	{
		MUTEX_LOCK( mutex );

		assert( simgraph_main_thread == pthread_self() );
		for(  auto & page : tilepage  ) {
			glDeleteTextures( 1, &gltexFromTexname( page ) );
		}
		tiletex.clear();
		tilepage.clear();

		MUTEX_UNLOCK( mutex );
	}

	void doUpload( TextureAtlas_Texname const &tex,
	               scr_coord_val w, scr_coord_val h,
	               scr_coord_val pitch, uint8_t align,
	               GLenum internalformat,
	               GLenum format, GLenum type,
	               void const *data )
	{
		assert( gltexFromTexname( tex ) != 0 );
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( tex ) );

		glPixelStorei( GL_UNPACK_ROW_LENGTH, pitch );
		glPixelStorei( GL_UNPACK_ALIGNMENT, align );
		glPixelStorei( GL_UNPACK_SKIP_PIXELS, 0 );
		glPixelStorei( GL_UNPACK_SKIP_ROWS, 0 );

		glTexImage2D( GL_TEXTURE_2D, 0,
		              internalformat,
		              w, h, 0,
		              format, type,
		              data );
	}

#ifdef MULTI_THREAD
	void deferUpload( TextureAtlas_Texname const &tex,
	                  scr_coord_val w, scr_coord_val h,
	                  scr_coord_val pitch, uint8_t align,
	                  GLenum internalformat,
	                  GLenum format, GLenum type,
	                  void const *data, size_t size )
	{
		UploadInfo i;
		i.page = tex.page;
		i.w = w;
		i.h = h;
		i.pitch = pitch;
		i.align = align;
		i.internalformat = internalformat;
		i.format = format;
		i.type = type;
		i.data.resize( size );
		memcpy( i.data.data(), data, size );
		MUTEX_LOCK( mutex );
		uploads.emplace_back( std::move( i ) );
		MUTEX_UNLOCK( mutex );
	}

	void deferUpload( TextureAtlas_Texname const &tex,
	                        scr_coord_val w, scr_coord_val h,
	                        scr_coord_val pitch, uint8_t align,
	                        GLenum internalformat,
	                        GLenum format, GLenum type,
	                        std::vector<char> &&data )
	{
		UploadInfo i;
		i.page = tex.page;
		i.w = w;
		i.h = h;
		i.pitch = pitch;
		i.align = align;
		i.internalformat = internalformat;
		i.format = format;
		i.type = type;
		i.data = std::move( data );
		MUTEX_LOCK( mutex );
		uploads.emplace_back( std::move( i ) );
		MUTEX_UNLOCK( mutex );
	}

	void uploadUploads()
	{
		assert( simgraph_main_thread == pthread_self() );
		MUTEX_LOCK( mutex );
		for(  auto &el : uploads  ) {
			doUpload( tilepage[el.page], el.w, el.h, el.pitch, el.align,
			          el.internalformat, el.format, el.type, el.data.data() );
		}
		uploads.clear();
		MUTEX_UNLOCK( mutex );
	}

	bool realizeTexPages() {
		if(  !need_gen_tex  ) {
			return false;
		}
		for(  auto &page : tilepage  ) {
			if(  gltexFromTexname( page ) == 0  ) {
				genTex( page );
				assert( gltexFromTexname( page ) != 0 );
			}
		}

		need_gen_tex = false;

		return true;
	}

	void updateTexname(TextureAtlas_Texname &tex)
	{
		if(  tex.atlas != atlasid  ) {
			return;
		}
		gltexFromTexname( tex ) = gltexFromTexname( tilepage[tex.page] );
	}
#endif

	void uploadTextureData(TextureAtlas_Texname const &tex,
	                       scr_coord_val w, scr_coord_val h,
	                       scr_coord_val pitch, uint8_t align,
	                       GLenum internalformat,
	                       GLenum format, GLenum type,
	                       void const *data, size_t size)
	{
#ifndef MULTI_THREAD
		(void)size;
#endif
#ifdef MULTI_THREAD
		assert( tex.atlas == atlasid );
		if(  simgraph_main_thread == pthread_self() && false  ) {
#endif
			doUpload( tex, w, h, pitch, align, internalformat, format, type, data );
#ifdef MULTI_THREAD
		}
		else {
			deferUpload( tex, w, h, pitch, align, internalformat, format, type, data, size );
		}
#endif
	}

	void uploadTextureData(TextureAtlas_Texname const &tex,
	                       scr_coord_val w, scr_coord_val h,
	                       scr_coord_val pitch, uint8_t align,
	                       GLenum internalformat,
	                       GLenum format, GLenum type,
	                       std::vector<char> &&data)
	{
#ifdef MULTI_THREAD
		assert( tex.atlas == atlasid );
		if(  simgraph_main_thread == pthread_self() && false  ) {
#endif
			doUpload( tex, w, h, pitch, align, internalformat, format, type, data.data() );
#ifdef MULTI_THREAD
		}
		else {
			deferUpload( tex, w, h, pitch, align, internalformat, format, type, std::move(data) );
		}
#endif
	}


};

struct PIX32
{
	uint8_t R;
	uint8_t G;
	uint8_t B;
	uint8_t A;
};
struct ArrayInfo
{
	uint64_t hash;
	int change_ctr;
	int use_ctr;
};

static GLvec2f makeVec2f(GLfloat x, GLfloat y)
{
	GLvec2f v;
	v.x = x;
	v.y = y;
	return v;
}

static GLvec3s makeVec3s(GLshort x, GLshort y, GLshort z)
{
	GLvec3s v;
	v.x = x;
	v.y = y;
	v.z = z;
	return v;
}

static GLcolorf makeColor(GLfloat r, GLfloat g, GLfloat b, GLfloat a)
{
	GLcolorf c = { r, g, b, a };
	return c;
}

static GLcolorf makeColor_rgb(PIXVAL colval)
{
	return makeColor( ( colval & 0xf800 ) / float( 0x10000 ),
	                  ( colval & 0x07e0 ) / float( 0x00800 ),
	                  ( colval & 0x001f ) / float( 0x00020 ),
	                  1 );
}

static GLvec4f toVec4(GLcolorf const &c)
{
	GLvec4f v;
	v.glcolor = c;
	return v;
}

struct DrawCommandKey {
	constant_clipping_info_t cr;
	TextureAtlas_Texname tex;
	TextureAtlas_Texname rgbmap_tex;
	TextureAtlas_Texname alphatex;
	unsigned int uses_tex: 1;
	unsigned int uses_rgbmap_tex: 1;
	unsigned int uses_alphatex: 1;
	bool operator==(DrawCommandKey const &b) const
	{
		if(  cr != b.cr  ) {
			return false;
		}
		if(  tex != b.tex  ) {
			return false;
		}
		if(  rgbmap_tex != b.rgbmap_tex  ) {
			return false;
		}
		if(  alphatex != b.alphatex  ) {
			return false;
		}
		if(  uses_tex != b.uses_tex  ) {
			return false;
		}
		if(  uses_rgbmap_tex != b.uses_rgbmap_tex  ) {
			return false;
		}
		if(  uses_alphatex != b.uses_alphatex  ) {
			return false;
		}
		return true;
	}
	bool operator!=(DrawCommandKey const &b) const
	{
		return !( *this == b );
	}

};
struct DrawCommand
{
	DrawCommandKey key;
	//for stencil
	scr_coord_val min_x;
	scr_coord_val min_y;
	scr_coord_val max_x;
	scr_coord_val max_y;
};

static GLvec2s make_GLvec2s(GLshort x, GLshort y)
{
	GLvec2s v = { { {x,y} } };
	return v;
}

struct CombinedVertex
{
	GLvec4f alpha;
	GLvec4f color;
	GLvec2f texcoord;
	GLvec2f alphacoord;
	GLvec3s vertex;
};

struct CombinedVertex4
{
	CombinedVertex cvs[4];
};

struct  CopyVertex
{
	GLfloat vx1;
	GLfloat vy1;
	GLfloat tx1;
	GLfloat ty1;
};

}

using namespace simgraphgl;

#ifdef MULTI_THREAD
clipping_info_t clips[MAX_THREADS];
#define CR0 clips[0]
#else
clipping_info_t clips;
#define CR0 clips
#endif

#define CR clips CLIP_NUM_INDEX

static font_t default_font;

// needed for resizing gui
static int default_font_numberwidth = 0;


#define LIGHT_COUNT (15)
#define MAX_PLAYER_COUNT (16)

#define RGBMAPSIZE (0x8000+LIGHT_COUNT+MAX_PLAYER_COUNT+1024 /* 343 transparent */)

// RGB 555/565 specific functions

// different masks needed for RGB 555 and RGB 565 for blending
#ifdef RGB555
#define ONE_OUT (0x3DEF) // mask out bits after applying >>1
#define TWO_OUT (0x1CE7) // mask out bits after applying >>2
#define MASK_32 (0x03e0f81f) // mask out bits after transforming to 32bit
inline PIXVAL rgb(PIXVAL r, PIXVAL g, PIXVAL b) { return (r << 10) | (g << 5) | b; }
inline PIXVAL red(PIXVAL rgb) { return  rgb >> 10; }
inline PIXVAL green(PIXVAL rgb) { return (rgb >> 5) & 0x1F; }
#else
#define ONE_OUT (0x7bef) // mask out bits after applying >>1
#define TWO_OUT (0x39E7) // mask out bits after applying >>2
#define MASK_32 (0x07e0f81f) // mask out bits after transforming to 32bit
inline PIXVAL rgb(PIXVAL r, PIXVAL g, PIXVAL b) { return (r << 11) | (g << 5) | b; }
inline PIXVAL red(PIXVAL rgb) { return rgb >> 11; }
inline PIXVAL green(PIXVAL rgb) { return (rgb >> 5) & 0x3F; }
#endif
inline PIXVAL blue(PIXVAL rgb) { return  rgb & 0x1F; }

/**
 * Implement shift-and-mask for rgb values:
 * shift-right by 1 or 2, and mask it to a valid rgb number.
 */
inline PIXVAL rgb_shr1(PIXVAL c) { return (c >> 1) & ONE_OUT; }
inline PIXVAL rgb_shr2(PIXVAL c) { return (c >> 2) & TWO_OUT; }


/*
 * mapping tables for RGB 555 to actual output format
 * plus the special (player, day&night) colors appended
 *
 * 0x0000 - 0x7FFF: RGB 555 colors
 * 0x8000 - 0x800F: Player colors
 * 0x8010 - 0x001F: Day&Night special colors
 * The following transparent colors are not in the colortable
 * 0x8020 - 0x83E0: special colors in 31 transparency levels
 * 0x83E1 - 0xFFE1: 3 4 3 RGB transparent colors in 31 transparency levels
 * transparency levels are in 1/32nds to 31/32nds
 * the 31 transparency levels for each color occupy consecutive indexes
 *
 * see also descriptor/writer/image_writer.cc: pixrgb_to_pixval() for the generator
 */
#ifdef MULTI_THREAD
static pthread_mutex_t rgbmap_mutex = PTHREAD_MUTEX_INITIALIZER;
#endif

static PIXVAL rgbmap_day_night[RGBMAPSIZE];
static TextureAtlas_Texname rgbmap_day_night_tex;


/*
 * same as rgbmap_day_night, but always daytime colors
 */
static PIXVAL rgbmap_all_day[RGBMAPSIZE];
static TextureAtlas_Texname rgbmap_all_day_tex;

/*
 * mapping table for special-colors (AI player colors)
 * to actual output format - day&night mode
 * 16 sets of 16 colors
 */
static PIXVAL specialcolormap_day_night[256];


/*
 * mapping table for special-colors (AI player colors)
 * to actual output format - all day mode
 * 16 sets of 16 colors
 */
PIXVAL specialcolormap_all_day[256];

// offsets of first and second company color
static uint8 player_offsets[MAX_PLAYER_COUNT][2];


/*
 * Image map descriptor structure
 */
struct imd {
	uint32 len; // base image data size (used to prevent accesses past base_data)

	sint16 base_x; // min x offset
	sint16 base_y; // min y offset
	sint16 base_w; // width
	sint16 base_h; // height

	STORED_PIXVAL* base_data; // original image data, stored space

	TextureAtlas_Texname base_tex;
	GLfloat base_x1;
	GLfloat base_y1;
	GLfloat base_tex_w;
	GLfloat base_tex_h;
	TextureAtlas_Texname index_tex;
	GLfloat index_x1;
	GLfloat index_y1;
	GLfloat index_tex_w;
	GLfloat index_tex_h;

	sint32 zoom_num;
	sint32 zoom_den;
	float zoom;
	uint32 flags;
};

#define FLAG_ZOOMABLE (4)

#define TRANSPARENT_RUN (0x8000u)

static scr_coord_val disp_width         = 640; // pitch (in pixels) of the render target texture
static scr_coord_val disp_actual_width  = 640; // window width
static scr_coord_val disp_height        = 480; // window height


/*
 * Image table
 */
static std::vector<imd> images;

#define CHARATLASID 1
#define RGBAATLASID 2
#define RGBMAPATLASID 4
#define ARRAYATLASID 5
static TiledTextureAtlas<uint32_t> charatlas(GL_ALPHA, GL_ALPHA, 1024, 1024, GL_UNSIGNED_BYTE, CHARATLASID);
static TiledTextureAtlas<uintptr_t> rgbaatlas(GL_RGBA, GL_RGBA, 4096, 4096, GL_UNSIGNED_BYTE, RGBAATLASID);
static UntiledTextureAtlas<uint64_t> rgbmap_cache(RGBMAPATLASID);
static std::unordered_map<void const *,ArrayInfo> arrayInfo;
static UntiledTextureAtlas<void const *> arrayatlas(ARRAYATLASID);

static uint8 player_night=0xFF;
static uint8 player_day=0xFF;

static int light_level = 0;
static int night_shift = -1;

/*
 * gl buffers
 */
static int const gl_max_commands = 16384;
static GLuint gl_indices_buffer_name;
static GLuint gl_vertices_buffer_name;
static GLuint gl_stencil_vertices_buffer_name;
static GLuint gl_copy_vertices_buffer_name;

static CopyVertex gl_copy_vertices[4] = {
	{ 0.0,      1.0 * 100, 0.0, 0.0},
	{ 0.0,      0.0,     0.0, 1.0},
	{ 1.0 * 100,  1.0 * 100, 1.0, 0.0},
	{ 1.0 * 100,  0.0,     1.0, 1.0}
};


/*
 * special colors during daytime
 */
static rgb888_t display_day_lights[LIGHT_COUNT] = {
	{ 0x57, 0x65, 0x6F }, // Dark windows, lit yellowish at night
	{ 0x7F, 0x9B, 0xF1 }, // Lighter windows, lit blueish at night
	{ 0xFF, 0xFF, 0x53 }, // Yellow light
	{ 0xFF, 0x21, 0x1D }, // Red light
	{ 0x01, 0xDD, 0x01 }, // Green light
	{ 0x6B, 0x6B, 0x6B }, // Non-darkening grey 1 (menus)
	{ 0x9B, 0x9B, 0x9B }, // Non-darkening grey 2 (menus)
	{ 0xB3, 0xB3, 0xB3 }, // non-darkening grey 3 (menus)
	{ 0xC9, 0xC9, 0xC9 }, // Non-darkening grey 4 (menus)
	{ 0xDF, 0xDF, 0xDF }, // Non-darkening grey 5 (menus)
	{ 0xE3, 0xE3, 0xFF }, // Nearly white light at day, yellowish light at night
	{ 0xC1, 0xB1, 0xD1 }, // Windows, lit yellow
	{ 0x4D, 0x4D, 0x4D }, // Windows, lit yellow
	{ 0xE1, 0x00, 0xE1 }, // purple light for signals
	{ 0x01, 0x01, 0xFF }  // blue light
};


/*
 * special colors during nighttime
 */
static rgb888_t display_night_lights[LIGHT_COUNT] = {
	{ 0xD3, 0xC3, 0x80 }, // Dark windows, lit yellowish at night
	{ 0x80, 0xC3, 0xD3 }, // Lighter windows, lit blueish at night
	{ 0xFF, 0xFF, 0x53 }, // Yellow light
	{ 0xFF, 0x21, 0x1D }, // Red light
	{ 0x01, 0xDD, 0x01 }, // Green light
	{ 0x6B, 0x6B, 0x6B }, // Non-darkening grey 1 (menus)
	{ 0x9B, 0x9B, 0x9B }, // Non-darkening grey 2 (menus)
	{ 0xB3, 0xB3, 0xB3 }, // non-darkening grey 3 (menus)
	{ 0xC9, 0xC9, 0xC9 }, // Non-darkening grey 4 (menus)
	{ 0xDF, 0xDF, 0xDF }, // Non-darkening grey 5 (menus)
	{ 0xFF, 0xFF, 0xE3 }, // Nearly white light at day, yellowish light at night
	{ 0xD3, 0xC3, 0x80 }, // Windows, lit yellow
	{ 0xD3, 0xC3, 0x80 }, // Windows, lit yellow
	{ 0xE1, 0x00, 0xE1 }, // purple light for signals
	{ 0x01, 0x01, 0xFF }  // blue light
};


// the players colors and colors for simple drawing operations
// each 8 colors are a player color
static const rgb888_t special_pal[SPECIAL_COLOR_COUNT] =
{
	{  36,  75, 103 }, {  57,  94, 124 }, {  76, 113, 145 }, {  96, 132, 167 }, { 116, 151, 189 }, { 136, 171, 211 }, { 156, 190, 233 }, { 176, 210, 255 },
	{  88,  88,  88 }, { 107, 107, 107 }, { 125, 125, 125 }, { 144, 144, 144 }, { 162, 162, 162 }, { 181, 181, 181 }, { 200, 200, 200 }, { 219, 219, 219 },
	{  17,  55, 133 }, {  27,  71, 150 }, {  37,  86, 167 }, {  48, 102, 185 }, {  58, 117, 202 }, {  69, 133, 220 }, {  79, 149, 237 }, {  90, 165, 255 },
	{ 123,  88,   3 }, { 142, 111,   4 }, { 161, 134,   5 }, { 180, 157,   7 }, { 198, 180,   8 }, { 217, 203,  10 }, { 236, 226,  11 }, { 255, 249,  13 },
	{  86,  32,  14 }, { 110,  40,  16 }, { 134,  48,  18 }, { 158,  57,  20 }, { 182,  65,  22 }, { 206,  74,  24 }, { 230,  82,  26 }, { 255,  91,  28 },
	{  34,  59,  10 }, {  44,  80,  14 }, {  53, 101,  18 }, {  63, 122,  22 }, {  77, 143,  29 }, {  92, 164,  37 }, { 106, 185,  44 }, { 121, 207,  52 },
	{   0,  86,  78 }, {   0, 108,  98 }, {   0, 130, 118 }, {   0, 152, 138 }, {   0, 174, 158 }, {   0, 196, 178 }, {   0, 218, 198 }, {   0, 241, 219 },
	{  74,   7, 122 }, {  95,  21, 139 }, { 116,  37, 156 }, { 138,  53, 173 }, { 160,  69, 191 }, { 181,  85, 208 }, { 203, 101, 225 }, { 225, 117, 243 },
	{  59,  41,   0 }, {  83,  55,   0 }, { 107,  69,   0 }, { 131,  84,   0 }, { 155,  98,   0 }, { 179, 113,   0 }, { 203, 128,   0 }, { 227, 143,   0 },
	{  87,   0,  43 }, { 111,  11,  69 }, { 135,  28,  92 }, { 159,  45, 115 }, { 183,  62, 138 }, { 230,  74, 174 }, { 245, 121, 194 }, { 255, 156, 209 },
	{  20,  48,  10 }, {  44,  74,  28 }, {  68,  99,  45 }, {  93, 124,  62 }, { 118, 149,  79 }, { 143, 174,  96 }, { 168, 199, 113 }, { 193, 225, 130 },
	{  54,  19,  29 }, {  82,  44,  44 }, { 110,  69,  58 }, { 139,  95,  72 }, { 168, 121,  86 }, { 197, 147, 101 }, { 226, 173, 115 }, { 255, 199, 130 },
	{   8,  11, 100 }, {  14,  22, 116 }, {  20,  33, 139 }, {  26,  44, 162 }, {  41,  74, 185 }, {  57, 104, 208 }, {  76, 132, 231 }, {  96, 160, 255 },
	{  43,  30,  46 }, {  68,  50,  85 }, {  93,  70, 110 }, { 118,  91, 130 }, { 143, 111, 170 }, { 168, 132, 190 }, { 193, 153, 210 }, { 219, 174, 230 },
	{  63,  18,  12 }, {  90,  38,  30 }, { 117,  58,  42 }, { 145,  78,  55 }, { 172,  98,  67 }, { 200, 118,  80 }, { 227, 138,  92 }, { 255, 159, 105 },
	{  11,  68,  30 }, {  33,  94,  56 }, {  54, 120,  81 }, {  76, 147, 106 }, {  98, 174, 131 }, { 120, 201, 156 }, { 142, 228, 181 }, { 164, 255, 207 },
	{  64,   0,   0 }, {  96,   0,   0 }, { 128,   0,   0 }, { 192,   0,   0 }, { 255,   0,   0 }, { 255,  64,  64 }, { 255,  96,  96 }, { 255, 128, 128 },
	{   0, 128,   0 }, {   0, 196,   0 }, {   0, 225,   0 }, {   0, 240,   0 }, {   0, 255,   0 }, {  64, 255,  64 }, {  94, 255,  94 }, { 128, 255, 128 },
	{   0,   0, 128 }, {   0,   0, 192 }, {   0,   0, 224 }, {   0,   0, 255 }, {   0,  64, 255 }, {   0,  94, 255 }, {   0, 106, 255 }, {   0, 128, 255 },
	{ 128,  64,   0 }, { 193,  97,   0 }, { 215, 107,   0 }, { 235, 118,   0 }, { 255, 128,   0 }, { 255, 149,  43 }, { 255, 170,  85 }, { 255, 193, 132 },
	{   8,  52,   0 }, {  16,  64,   0 }, {  32,  80,   4 }, {  48,  96,   4 }, {  64, 112,  12 }, {  84, 132,  20 }, { 104, 148,  28 }, { 128, 168,  44 },
	{ 164, 164,   0 }, { 180, 180,   0 }, { 193, 193,   0 }, { 215, 215,   0 }, { 235, 235,   0 }, { 255, 255,   0 }, { 255, 255,  64 }, { 255, 255, 128 },
	{  32,   4,   0 }, {  64,  20,   8 }, {  84,  28,  16 }, { 108,  44,  28 }, { 128,  56,  40 }, { 148,  72,  56 }, { 168,  92,  76 }, { 184, 108,  88 },
	{  64,   0,   0 }, {  96,   8,   0 }, { 112,  16,   0 }, { 120,  32,   8 }, { 138,  64,  16 }, { 156,  72,  32 }, { 174,  96,  48 }, { 192, 128,  64 },
	{  32,  32,   0 }, {  64,  64,   0 }, {  96,  96,   0 }, { 128, 128,   0 }, { 144, 144,   0 }, { 172, 172,   0 }, { 192, 192,   0 }, { 224, 224,   0 },
	{  64,  96,   8 }, {  80, 108,  32 }, {  96, 120,  48 }, { 112, 144,  56 }, { 128, 172,  64 }, { 150, 210,  68 }, { 172, 238,  80 }, { 192, 255,  96 },
	{  32,  32,  32 }, {  48,  48,  48 }, {  64,  64,  64 }, {  80,  80,  80 }, {  96,  96,  96 }, { 172, 172, 172 }, { 236, 236, 236 }, { 255, 255, 255 },
	{  41,  41,  54 }, {  60,  45,  70 }, {  75,  62, 108 }, {  95,  77, 136 }, { 113, 105, 150 }, { 135, 120, 176 }, { 165, 145, 218 }, { 198, 191, 232 }
};

//
// fwd decls
//

static PIXVAL          simgraphgl_palette_lookup             (palette_index_t idx);
static palette_index_t simgraphgl_palette_indexof            (PIXVAL color);
static rgb888_t        simgraphgl_get_color_rgb              (palette_index_t idx);
static rgb888_t        simgraphgl_get_pixval_rgb             (PIXVAL c);
static void            simgraphgl_env_t_rgb_to_system_colors ();
static void            simgraphgl_set_player_color_scheme    (const int player, const uint8 col1, const uint8 col2);
static void            simgraphgl_set_light_color            (int color_idx, rgb888_t day_colour, rgb888_t night_colour);
static void            simgraphgl_set_daynight_level         (int night);
static scr_coord_val   simgraphgl_set_base_raster_width      (scr_coord_val new_raster);
static int             simgraphgl_zoom_factor_up             ();
static int             simgraphgl_zoom_factor_down           ();
static uint32          simgraphgl_get_zoom_factor            ();
static bool            simgraphgl_init                       (scr_size window_size, sint16 full_screen);
static bool            simgraphgl_is_display_init            ();
static void            simgraphgl_exit                       ();
static void            simgraphgl_on_window_resized          (scr_size new_window_size);
static bool            simgraphgl_load_font                  (const char *fname, bool reload);
static image_id        simgraphgl_get_image_count            ();
static image_id        simgraphgl_register_image             (const image_t *image_in);
static void            simgraphgl_free_all_images_above      (image_id above );
static scr_rect        simgraphgl_get_base_image_offset      (image_id image);
static scr_rect        simgraphgl_get_image_offset           (image_id image);
static void            simgraphgl_mark_img_dirty             (image_id image, scr_coord_val xp, scr_coord_val yp);
static void            simgraphgl_mark_rect_dirty_wc         (scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2);
static void            simgraphgl_mark_rect_dirty_clip       (scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2  CLIP_NUM_DEF);
static void            simgraphgl_mark_screen_dirty          ();
static scr_size        simgraphgl_get_screen_size            ();
static void            simgraphgl_set_texture_ptr            (void *);
static void            simgraphgl_set_screen_actual_width    (scr_coord_val w);
static void            simgraphgl_set_screen_height          (scr_coord_val const h);
static scr_size        simgraphgl_get_best_matching_size     (const image_id n, sint16 zoom_percent);
static void            simgraphgl_fit_img_to_width           (const image_id n, sint16 new_w);
static void            simgraphgl_move_scroll_band           (scr_coord_val start_y, scr_coord_val x_offset, scr_coord_val h);
static void            simgraphgl_draw_img_aligned           (const image_id n, scr_rect area, int align, const bool dirty);
static void            simgraphgl_set_image_procs            (bool is_global);
static void            simgraphgl_draw_img_aux               (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_rezoomed_img_blend    (const image_id, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_rezoomed_img_alpha    (const image_id, const image_id, const unsigned, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_color_img             (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_base_img              (const image_id, scr_coord_val, scr_coord_val, const sint8, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_base_img_blend        (const image_id, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, const bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_base_img_alpha        (const image_id, const image_id, const unsigned, scr_coord_val, scr_coord_val, const sint8, const FLAGGED_PIXVAL, const bool, bool  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_stretch_map           (const stretch_map_t &imag, scr_rect area);
static void            simgraphgl_draw_stretch_map_blend     (const stretch_map_t &imag, scr_rect area, FLAGGED_PIXVAL color);
static PIXVAL          simgraphgl_blend_colors               (PIXVAL background, PIXVAL foreground, int percent_blend);
static void            simgraphgl_tint_rect                  (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL colval, int opacity);
static void            simgraphgl_draw_rect                  (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty);
static void            simgraphgl_draw_rect_clipped          (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty  CLIP_NUM_DEF);
static void            simgraphgl_draw_rect_colors_clipped   (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL* color, scr_coord_val num_colors, bool horizontal, bool dirty  CLIP_NUM_DEF);
static void            simgraphgl_draw_rounded_rect_clipped  (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty);
static void            simgraphgl_draw_vline_clipped         (scr_coord_val xp, scr_coord_val yp, scr_coord_val h, PIXVAL color, bool dirty  CLIP_NUM_DEF);
static void            simgraphgl_flush_framebuffer          ();
static void            simgraphgl_set_cursor_visible         (bool show);
static void            simgraphgl_set_default_cursor         (int cursor_id);
static void            simgraphgl_set_show_load_cursor       (bool show);
static void            simgraphgl_draw_array                 (scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, const PIXVAL *arr);
static scr_coord_val   simgraphgl_calc_text_width_n          (const char *text, size_t len);
static scr_size        simgraphgl_calc_multiline_text_size   (const char *text);
static size_t          simgraphgl_calc_text_index_for_width  (const char *, scr_coord_val);
static bool            simgraphgl_font_has_character         (utf16 char_code);
static utf32           simgraphgl_get_next_char_with_metrics (const char* &text, unsigned char &byte_length, unsigned char &pixel_width);
static utf32           simgraphgl_get_prev_char_with_metrics (const char* &text, const char *const text_start, unsigned char &byte_length, unsigned char &pixel_width);
static scr_coord_val   simgraphgl_get_char_width             (utf32 c);
static scr_coord_val   simgraphgl_get_number_width           ();
static scr_coord_val   simgraphgl_draw_text_clipped_n        (scr_coord_val x, scr_coord_val y, const char* txt, control_alignment_t flags, const PIXVAL color, bool dirty, sint32 len  CLIP_NUM_DEF);
static scr_coord_val   simgraphgl_draw_multiline_text        (scr_coord_val, scr_coord_val, const char *, PIXVAL);
static void            simgraphgl_draw_text_ellipsis_shadowed(scr_rect, const char *, int, PIXVAL, bool, bool, PIXVAL);
static void            simgraphgl_draw_text_outlined         (scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int);
static void            simgraphgl_draw_text_shadowed         (scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, const char *, int);
static void            simgraphgl_draw_box3d                 (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, PIXVAL, bool);
static void            simgraphgl_draw_box3d_clipped         (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL, PIXVAL);
static void            simgraphgl_draw_textbox3d_clipped     (scr_coord_val, scr_coord_val, FLAGGED_PIXVAL, FLAGGED_PIXVAL, const char *, int  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_draw_line                  (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL);
static void            simgraphgl_draw_line_dotted           (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, PIXVAL);
static void            simgraphgl_draw_empty_circle          (scr_coord_val, scr_coord_val, int, const PIXVAL);
static void            simgraphgl_draw_filled_circle         (scr_coord_val, scr_coord_val, int, const PIXVAL);
static void            simgraphgl_draw_bezier                (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL, scr_coord_val, scr_coord_val);
static void            simgraphgl_draw_right_triangle        (scr_coord_val, scr_coord_val, scr_coord_val, const PIXVAL, const bool);
static bool            simgraphgl_take_screenshot            (const scr_rect &, const char *);
static void            simgraphgl_draw_signal_direction      (scr_coord_val, scr_coord_val, uint8, uint8, PIXVAL, PIXVAL, bool, uint8);
static void            simgraphgl_set_clip_rect              (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val  CLIP_NUM_DEF, bool fit);
static clip_dimension  simgraphgl_get_clip_rect              (CLIP_NUM_DEF_NOUSE0);
static void            simgraphgl_push_clip_rect             (scr_coord_val, scr_coord_val, scr_coord_val, scr_coord_val  CLIP_NUM_DEF_NOUSE);
static void            simgraphgl_swap_clip_rect             (CLIP_NUM_DEF_NOUSE0);
static void            simgraphgl_pop_clip_rect              (CLIP_NUM_DEF_NOUSE0);
static void            simgraphgl_add_poly_clip              (int x0,int y0, int x1, int y1, int ribi  CLIP_NUM_DEF);
static void            simgraphgl_clear_all_poly_clip        (CLIP_NUM_DEF0);
static void            simgraphgl_activate_ribi_clip         (int ribi  CLIP_NUM_DEF);


simgraph_t g_simgraphgl = {
	/*.type                      =*/ SIMGRAPH_TYPE_SOFTWARE,

	/*.tile_raster_width         =*/ 16, // zoomed
	/*.base_tile_raster_width    =*/ 16, // original
	/*.current_tile_raster_width =*/ 0,
	/*.draw_normal               =*/ NULL,
	/*.draw_color                =*/ NULL,
	/*.draw_blend                =*/ NULL,
	/*.draw_alpha                =*/ NULL,

	/*.zoom_num =*/ { 2, 7, 3, 11, 4, 5, 9, 1, 3, 5, 1, 3, 1,  3, 1,  3,  1 },
	/*.zoom_den =*/ { 1, 4, 2,  8, 3, 4, 8, 1, 4, 8, 2, 8, 4, 16, 8, 32, 16 },

	/*.palette_lookup              =*/ simgraphgl_palette_lookup,
	/*.palette_indexof             =*/ simgraphgl_palette_indexof,
	/*.get_color_rgb               =*/ simgraphgl_get_color_rgb,
	/*.pixval_to_rgb               =*/ simgraphgl_get_pixval_rgb,
	/*.env_t_rgb_to_system_colors  =*/ simgraphgl_env_t_rgb_to_system_colors,
	/*.set_player_color_scheme     =*/ simgraphgl_set_player_color_scheme,
	/*.set_light_color             =*/ simgraphgl_set_light_color,
	/*.set_daynight_level          =*/ simgraphgl_set_daynight_level,

	/*.set_base_raster_width       =*/ simgraphgl_set_base_raster_width,
	/*.zoom_factor_up              =*/ simgraphgl_zoom_factor_up,
	/*.zoom_factor_down            =*/ simgraphgl_zoom_factor_down,
	/*.get_zoom_factor             =*/ simgraphgl_get_zoom_factor,
	/*.init                        =*/ simgraphgl_init,
	/*.is_display_init             =*/ simgraphgl_is_display_init,
	/*.exit                        =*/ simgraphgl_exit,
	/*.on_window_resized           =*/ simgraphgl_on_window_resized,
	/*.load_font                   =*/ simgraphgl_load_font,
	/*.get_image_count             =*/ simgraphgl_get_image_count,
	/*.register_image              =*/ simgraphgl_register_image,
	/*.free_all_images_above       =*/ simgraphgl_free_all_images_above,
	/*.get_base_image_offset       =*/ simgraphgl_get_base_image_offset,
	/*.get_image_offset            =*/ simgraphgl_get_image_offset,
	/*.mark_img_dirty              =*/ simgraphgl_mark_img_dirty,
	/*.mark_rect_dirty_wc          =*/ simgraphgl_mark_rect_dirty_wc,
	/*.mark_rect_dirty_clip        =*/ simgraphgl_mark_rect_dirty_clip,
	/*.mark_screen_dirty           =*/ simgraphgl_mark_screen_dirty,
	/*.get_screen_size             =*/ simgraphgl_get_screen_size,
	/*.set_texture_ptr             =*/ simgraphgl_set_texture_ptr,
	/*.set_screen_height           =*/ simgraphgl_set_screen_height,
	/*.set_screen_actual_width     =*/ simgraphgl_set_screen_actual_width,
	/*.get_best_matching_size      =*/ simgraphgl_get_best_matching_size,
	/*.fit_img_to_width            =*/ simgraphgl_fit_img_to_width,
	/*.move_scroll_band            =*/ simgraphgl_move_scroll_band,
	/*.set_image_procs             =*/ simgraphgl_set_image_procs,
	/*.draw_img_aligned            =*/ simgraphgl_draw_img_aligned,
	/*.draw_img_aux                =*/ simgraphgl_draw_img_aux,
	/*.draw_rezoomed_img_blend     =*/ simgraphgl_draw_rezoomed_img_blend,
	/*.draw_rezoomed_img_alpha     =*/ simgraphgl_draw_rezoomed_img_alpha,
	/*.draw_color_img              =*/ simgraphgl_draw_color_img,
	/*.draw_base_img               =*/ simgraphgl_draw_base_img,
	/*.draw_base_img_blend         =*/ simgraphgl_draw_base_img_blend,
	/*.draw_base_img_alpha         =*/ simgraphgl_draw_base_img_alpha,
	/*.draw_stretch_map            =*/ simgraphgl_draw_stretch_map,
	/*.draw_stretch_map_blend      =*/ simgraphgl_draw_stretch_map_blend,
	/*.blend_colors                =*/ simgraphgl_blend_colors,
	/*.tint_rect                   =*/ simgraphgl_tint_rect,
	/*.draw_rect                   =*/ simgraphgl_draw_rect,
	/*.draw_rect_clipped           =*/ simgraphgl_draw_rect_clipped,
	/*.draw_rect_colors_clipped    =*/ simgraphgl_draw_rect_colors_clipped,
	/*.draw_rounded_rect_clipped   =*/ simgraphgl_draw_rounded_rect_clipped,
	/*.draw_vline_clipped          =*/ simgraphgl_draw_vline_clipped,
	/*.flush_framebuffer           =*/ simgraphgl_flush_framebuffer,
	/*.set_cursor_visible          =*/ simgraphgl_set_cursor_visible,
	/*.set_default_cursor          =*/ simgraphgl_set_default_cursor,
	/*.set_show_load_cursor        =*/ simgraphgl_set_show_load_cursor,
	/*.draw_array                  =*/ simgraphgl_draw_array,
	/*.font_has_character          =*/ simgraphgl_font_has_character,
	/*.get_char_width              =*/ simgraphgl_get_char_width,
	/*.get_number_width            =*/ simgraphgl_get_number_width,
	/*.get_next_char_with_metrics  =*/ simgraphgl_get_next_char_with_metrics,
	/*.get_prev_char_with_metrics  =*/ simgraphgl_get_prev_char_with_metrics,
	/*.calc_text_width_n           =*/ simgraphgl_calc_text_width_n,
	/*.calc_multiline_text_size    =*/ simgraphgl_calc_multiline_text_size,
	/*.calc_text_index_for_width   =*/ simgraphgl_calc_text_index_for_width,
	/*.draw_text_clipped_n         =*/ simgraphgl_draw_text_clipped_n,
	/*.draw_multiline_text         =*/ simgraphgl_draw_multiline_text,
	/*.draw_text_ellipsis_shadowed =*/ simgraphgl_draw_text_ellipsis_shadowed,
	/*.draw_text_outlined          =*/ simgraphgl_draw_text_outlined,
	/*.draw_text_shadowed          =*/ simgraphgl_draw_text_shadowed,
	/*.draw_box3d                  =*/ simgraphgl_draw_box3d,
	/*.draw_box3d_clipped          =*/ simgraphgl_draw_box3d_clipped,
	/*.draw_textbox3d_clipped      =*/ simgraphgl_draw_textbox3d_clipped,
	/*.draw_line                   =*/ simgraphgl_draw_line,
	/*.draw_line_dotted            =*/ simgraphgl_draw_line_dotted,
	/*.draw_empty_circle           =*/ simgraphgl_draw_empty_circle,
	/*.draw_filled_circle          =*/ simgraphgl_draw_filled_circle,
	/*.draw_bezier                 =*/ simgraphgl_draw_bezier,
	/*.draw_right_triangle         =*/ simgraphgl_draw_right_triangle,
	/*.draw_signal_direction       =*/ simgraphgl_draw_signal_direction,
	/*.take_screenshot             =*/ simgraphgl_take_screenshot,
	/*.set_clip_rect               =*/ simgraphgl_set_clip_rect,
	/*.get_clip_rect               =*/ simgraphgl_get_clip_rect,
	/*.push_clip_rect              =*/ simgraphgl_push_clip_rect,
	/*.swap_clip_rect              =*/ simgraphgl_swap_clip_rect,
	/*.pop_clip_rect               =*/ simgraphgl_pop_clip_rect,
	/*.add_poly_clip               =*/ simgraphgl_add_poly_clip,
	/*.clear_all_poly_clip         =*/ simgraphgl_clear_all_poly_clip,
	/*.activate_ribi_clip          =*/ simgraphgl_activate_ribi_clip,
};

static uint32 zoom_factor = ZOOM_NEUTRAL;

static uint32 simgraphgl_get_zoom_factor() { return zoom_factor; }

// Pierre : glsl shaders for img_alpha

// combined shader
// note about gl_Color.a: selects between indexed color(0.0),
// texture color(0.5) and gl_Color.rgb(1.0)
// gl_Color.a      rgb
// 0.0             indexedrgb
// 0.5             index.rgb
// 1.0             gl_Color.rgb
// if v_alphaMask.rgb is all 0, the alpha texture is unused
// if v_alphaMask.a is 0, index.a is unused
// usage of textures:
// s_texAlpha: if v_alphaMask.rgb != 0,0,0
// s_texColor: if gl_Color.a != 1.0 || v_alphaMask.a != 0
// s_texRGBMap: if gl_Color.a == 0.0
static char const combined_fragmentShaderText[] =
	"uniform sampler2D s_texColor,s_texAlpha,s_texRGBMap;\n"
	"varying vec2 v_alpha_coord;\n"
	"varying vec2 v_color_coord;\n"
	"varying vec4 v_color;\n"
	"varying vec4 v_alphaMask;\n"
	"void main () {\n"
	"   vec4 alpha = texture2D(s_texAlpha,v_alpha_coord);\n"
	"   vec4 index = texture2D(s_texColor,v_color_coord);\n"
	"   vec3 indexedrgb = texture2D(s_texRGBMap,index.st).rgb;\n"
	"   vec3 rgb = indexedrgb;\n"
	"   rgb = mix(rgb,v_color.rgb,v_color.a);\n" //handle gl_Color.a = 0 and 1
	"   rgb = mix(index.rgb,rgb,abs(2.0*v_color.a-1.0));\n" //handle gl_Color.a = 0.5
	"   gl_FragColor.rgb = rgb;\n"
	"   gl_FragColor.a = clamp(alpha.r * v_alphaMask.r +\n"
	"                          alpha.g * v_alphaMask.g +\n"
	"                          alpha.b * v_alphaMask.b +\n"
	"                          index.a * v_alphaMask.a, 0.0, 1.0);\n"
	"   if(gl_FragColor.a < 0.01) discard;\n"
	"}\n";

//vertex shader
static char const combined_vertexShaderText[] =
	"attribute vec3 a_position;\n"
	"attribute vec2 a_alpha_coord;\n"
	"varying vec2 v_alpha_coord;\n"
	"attribute vec2 a_color_coord;\n"
	"varying vec2 v_color_coord;\n"
	"attribute vec4 a_color;\n"
	"varying vec4 v_color;\n"
	"attribute vec4 a_alphaMask;\n"
	"varying vec4 v_alphaMask;\n"
	"uniform mat4 u_MVP;\n"
	"void main () {\n"
	"   gl_Position = u_MVP * vec4(a_position,1);\n"
	"   v_alpha_coord = a_alpha_coord;\n"
	"   v_color_coord = a_color_coord;\n"
	"   v_color = a_color;\n"
	"   v_alphaMask = a_alphaMask;\n"
	"}\n";

static GLuint combined_program;
static GLuint combined_s_texColor_Location;
static GLuint combined_s_texRGBMap_Location;
static GLuint combined_s_texAlpha_Location;
static GLuint combined_u_MVP_Location;
static GLuint combined_a_position_Location;
static GLuint combined_a_alpha_coord_Location;
static GLuint combined_a_color_coord_Location;
static GLuint combined_a_color_Location;
static GLuint combined_a_alphaMask_Location;

static char const stencil_fragmentShaderText[] =
	"void main () {\n"
	"   gl_FragColor.rgba = vec4(0,0,0,0);\n"
	"}\n";

//vertex shader
static char const stencil_vertexShaderText[] =
	"attribute vec3 a_position;\n"
	"uniform mat4 u_MVP;\n"
	"void main () {\n"
	"   gl_Position = u_MVP * vec4(a_position,1);\n"
	"}\n";


static GLuint stencil_program;
static GLuint stencil_u_MVP_Location;
static GLuint stencil_a_position_Location;

static char const copy_fragmentShaderText[] =
	"uniform sampler2D s_texColor;\n"
	"varying vec2 v_color_coord;\n"
	"void main () {\n"
	"   gl_FragColor.rgba = texture2D(s_texColor,v_color_coord);\n"
	"}\n";

//vertex shader
static char const copy_vertexShaderText[] =
	"attribute vec3 a_position;\n"
	"attribute vec2 a_color_coord;\n"
	"varying vec2 v_color_coord;\n"
	"uniform mat4 u_MVP;\n"
	"void main () {\n"
	"   gl_Position = u_MVP * vec4(a_position,1);\n"
	"   v_color_coord = a_color_coord;\n"
	"}\n";


static GLuint copy_program;
static GLuint copy_s_texColor_Location;
static GLuint copy_u_MVP_Location;
static GLuint copy_a_color_coord_Location;
static GLuint copy_a_position_Location;

extern GLfloat gl_MVP_mat[];

#ifdef MULTI_THREAD
bool TextureAtlas_Texname::sane() const
{
	if(  !valid  ) {
		return true;
	}
	if(  gltex != 0  ) {
		return true;
	}
	switch( atlas ) {
	case CHARATLASID:
		return charatlas.need_gen_tex;
	case RGBAATLASID:
		return rgbaatlas.need_gen_tex;
	case RGBMAPATLASID:
		return rgbmap_cache.need_gen_tex;
	case ARRAYATLASID:
		return arrayatlas.need_gen_tex;
	default:
		return false;
	}
}
#endif

static inline rgb888_t pixval_to_rgb888(PIXVAL colour)
{
	// Scale each colour channel from 5 or 6 bits to 8 bits
#ifdef RGB555
	return {
		uint8( ( ( colour >> 10 ) & 0x1F ) * 0xFF / 0x1F ), // R
		uint8( ( ( colour >>  5 ) & 0x1F ) * 0xFF / 0x1F ), // G
		uint8( ( ( colour >>  0 ) & 0x1F ) * 0xFF / 0x1F ) // B
	};
#else
	return {
		uint8( ( ( colour >> 11 ) & 0x1F ) * 0xFF / 0x1F ), // R
		uint8( ( ( colour >>  5 ) & 0x3F ) * 0xFF / 0x3F ), // G
		uint8( ( ( colour >>  0 ) & 0x1F ) * 0xFF / 0x1F ) // B
	};
#endif
}


static inline PIXVAL pixval_to_rgb343(PIXVAL rgb)
{
	//         msb          lsb
	// rgb555: xrrrrrgggggbbbbb
	// rgb565: rrrrrggggggbbbbb
	// rgb343:       rrrggggbbb
#ifdef RGB555
	return ( ( rgb >> 5 ) & 0x0380 ) | ( ( rgb >>  3 ) & 0x0078 ) | ( ( rgb >> 2 ) & 0x07 );
#else
	return ( ( rgb >> 6 ) & 0x0380 ) | ( ( rgb >>  4 ) & 0x0078 ) | ( ( rgb >> 2 ) & 0x07 );
#endif
}


/*
 * Gets a colour index and returns RGB888
 */
static rgb888_t simgraphgl_get_color_rgb(palette_index_t idx)
{
	// special_pal has 224 rgb colors
	if(  idx < SPECIAL_COLOR_COUNT  ) {
		return special_pal[idx];
	}

	// if it uses one of the special light colours it's under display_day_lights
	if(  idx < SPECIAL_COLOR_COUNT + LIGHT_COUNT  ) {
		return display_day_lights[idx - SPECIAL_COLOR_COUNT];
	}

	// Return black for anything else
	return rgb888_t{0, 0, 0};
}


rgb888_t simgraphgl_get_pixval_rgb(PIXVAL c)
{
	return pixval_to_rgb888(c);
}


/**
 * Convert indexed colors to rgb and back
 */
static PIXVAL simgraphgl_palette_lookup(palette_index_t idx)
{
	return specialcolormap_all_day[idx];
}

static palette_index_t simgraphgl_palette_indexof(PIXVAL color)
{
	for(  PIXVAL i = 0; i <= 0xff; i++  ) {
		if(  specialcolormap_all_day[i] == color  ) {
			return (palette_index_t)i;
		}
	}
	return 0;
}


/*
 * Convert env_t colours from RGB888 to the system format
 */
static void simgraphgl_env_t_rgb_to_system_colors()
{
	// get system colours for the default colours or settings.xml
	env_t::default_window_title_color = get_system_color( env_t::default_window_title_color_rgb );
	env_t::front_window_text_color    = get_system_color( env_t::front_window_text_color_rgb );
	env_t::bottom_window_text_color   = get_system_color( env_t::bottom_window_text_color_rgb );
	env_t::tooltip_color              = get_system_color( env_t::tooltip_color_rgb );
	env_t::tooltip_textcolor          = get_system_color( env_t::tooltip_textcolor_rgb );
	env_t::cursor_overlay_color       = get_system_color( env_t::cursor_overlay_color_rgb );
	env_t::background_color           = get_system_color( env_t::background_color_rgb );
}


/* changes the raster width after loading */
static scr_coord_val simgraphgl_set_base_raster_width(scr_coord_val new_raster)
{
	scr_coord_val old = g_simgraphgl.base_tile_raster_width;
	g_simgraphgl.base_tile_raster_width = new_raster;
	g_simgraphgl.tile_raster_width = ( new_raster *  g_simgraphgl.zoom_num[zoom_factor] ) / g_simgraphgl.zoom_den[zoom_factor];
	return old;
}


// ----------------------------------- clipping routines ------------------------------------------


static scr_size simgraphgl_get_screen_size()
{
	return scr_size{ disp_actual_width, disp_height };
}


// replace texture pointer
static void simgraphgl_set_texture_ptr(void*)
{
	//noop, there is no global texture
}



// only use, if you are really really sure!
static void simgraphgl_set_screen_actual_width(scr_coord_val w)
{
	disp_actual_width = w;
}


static void simgraphgl_set_screen_height(scr_coord_val const h)
{
	disp_height = h;
}


/**
 * Clips intervall [x,x+w] such that left <= x and x+w <= right.
 * If @p w is negative, it stays negative.
 * @returns difference between old and new value of @p x.
 */
static inline int clip_intv(scr_coord_val &x, scr_coord_val &w, const scr_coord_val left, const scr_coord_val right)
{
	//exit early if it cannot fit
	if(  x + w < left || x > right  ) {
		w = -1;
		return 0;
	}
	scr_coord_val xx = min( x + w, right );
	scr_coord_val xoff = left - x;
	if(  xoff > 0  ) { // equivalent to x < left
		x = left;
	}
	else {
		xoff = 0;
	}
	w = xx - x;
	return xoff;
}

/// wrapper for clip_intv
static inline int clip_wh(scr_coord_val *x, scr_coord_val *w, const scr_coord_val left, const scr_coord_val right)
{
	return clip_intv( *x, *w, left, right );
}


/// wrapper for clip_intv, @returns whether @p w is positive
static inline bool clip_lr(scr_coord_val *x, scr_coord_val *w, const scr_coord_val left, const scr_coord_val right)
{
	clip_intv( *x, *w, left, right );
	return *w > 0;
}


/**
 * Get the clipping rectangle dimensions
 */
static clip_dimension simgraphgl_get_clip_rect(CLIP_NUM_DEF0)
{
	return CR.clip_rect;
}


/**
 * Set the clipping rectangle dimensions
 *
 * here, a pixel at coordinate xp is displayed if
 *  clip. x <= xp < clip.xx
 * the right-most pixel of an image located at xp with width w is displayed if
 *  clip.x < xp+w <= clip.xx
 * analogously for the y coordinate
 */
static void simgraphgl_set_clip_rect(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF, bool fit)
{
	if(  !fit  ) {
		clip_wh( &x, &w, 0, disp_width );
		clip_wh( &y, &h, 0, disp_height );
	}
	else {
		clip_wh( &x, &w, CR.clip_rect.x, CR.clip_rect.xx );
		clip_wh( &y, &h, CR.clip_rect.y, CR.clip_rect.yy );
	}

	CR.clip_rect.x = x;
	CR.clip_rect.y = y;
	CR.clip_rect.w = w;
	CR.clip_rect.h = h;
	CR.clip_rect.xx = x + w; // watch out, clips to scr_coord_val max
	CR.clip_rect.yy = y + h; // watch out, clips to scr_coord_val max
}

static void simgraphgl_push_clip_rect(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF)
{
	clip_dimension &rect = CR.clip_rect;
	clip_dimension &swap = CR.clip_rect_swap;
	bool &active = CR.swap_active;
	assert( !active );
	swap = rect;
	simgraphgl_set_clip_rect( x, y, w, h  CLIP_NUM_PAR, false );
	active = true;
}

static void simgraphgl_swap_clip_rect(CLIP_NUM_DEF0)
{
	clip_dimension &rect = CR.clip_rect;
	clip_dimension &swap = CR.clip_rect_swap;
	bool &active = CR.swap_active;
	if(  active  ) {
		clip_dimension save = rect;
		rect = swap;
		swap = save;
	}
}

static void simgraphgl_pop_clip_rect(CLIP_NUM_DEF0)
{
	clip_dimension &rect = CR.clip_rect;
	clip_dimension &swap = CR.clip_rect_swap;
	bool &active = CR.swap_active;
	if(  active  ) {
		rect = swap;
		active = false;
	}
}


static void build_stencil_for(std::vector<GLvec2s> &vertices,
                              int _x0, int _y0, int _x1, int _y1,
                              int min_x, int min_y, int max_x, int max_y)
{
	float x0 = _x0;
	float y0 = _y0;
	float x1 = _x1;
	float y1 = _y1;
	int dir0 = 0;//0 => west, 1 => nord, …
	int dir1 = 0;//0 => ost, 1 => süd, …
	float const extra = 0;
	//find intersections with the bounding box (min_x,min_y),(max_x,max_y)
	if(  _x0 != _x1 && _y0 != _y1  ) {
		if(  x0 < x1  ) {
			float xt0, yt0, xt1, yt1;
			xt0 = min_x;
			yt0 = (float)( min_x - x0 ) / ( x1 - x0 ) * ( y1 - y0 ) + y0;
			xt1 = max_x;
			yt1 = (float)( max_x - x0 ) / ( x1 - x0 ) * ( y1 - y0 ) + y0;
			x0 = xt0;
			y0 = yt0 - extra;
			x1 = xt1;
			y1 = yt1 + extra;
			dir0 = 3;
			dir1 = 1;
		}
		else {
			float xt0, yt0, xt1, yt1;
			xt0 = max_x;
			yt0 = (float)( max_x - x0 ) / ( x1 - x0 ) * ( y1 - y0 ) + y0;
			xt1 = min_x;
			yt1 = (float)( min_x - x0 ) / ( x1 - x0 ) * ( y1 - y0 ) + y0;
			x0 = xt0;
			y0 = yt0 + extra;
			x1 = xt1;
			y1 = yt1 - extra;
			dir0 = 1;
			dir1 = 3;
		}
		if(  y0 < min_y && y1 < min_y  ) {
			y0 = min_y;
			y1 = min_y;
		}
		else if(  y0 > max_y && y1 > max_y  ) {
			y0 = max_y;
			y1 = max_y;
		}
		else if(  y0 < y1  ) {
			float xt0, yt0, xt1, yt1;
			xt0 = (float)( min_y - y0 ) / ( y1 - y0 ) * ( x1 - x0 ) + x0;
			yt0 = min_y;
			xt1 = (float)( max_y - y0 ) / ( y1 - y0 ) * ( x1 - x0 ) + x0;
			yt1 = max_y;
			if(  yt0 > y0 || ( yt0 == y0 && dir0 == 1 )  ) {
				x0 = xt0 + extra;
				y0 = yt0;
				dir0 = 0;
			}
			if(  yt1 < y1 || ( yt1 == y1 && dir0 == 3 )  ) {
				x1 = xt1 - extra;
				y1 = yt1;
				dir1 = 2;
			}
		}
		else {
			float xt0, yt0, xt1, yt1;
			xt0 = (float)( max_y - y0 ) / ( y1 - y0 ) * ( x1 - x0 ) + x0;
			yt0 = max_y;
			xt1 = (float)( min_y - y0 ) / ( y1 - y0 ) * ( x1 - x0 ) + x0;
			yt1 = min_y;
			if(  yt0 < y0 || ( yt0 == y0 && dir0 == 3 )  ) {
				x0 = xt0 - extra;
				y0 = yt0;
				dir0 = 2;
			}
			if(  yt1 > y1 || ( yt1 == y1 && dir0 == 1 )  ) {
				x1 = xt1 + extra;
				y1 = yt1;
				dir1 = 0;
			}
		}
		if(  x0 < min_x && x1 < min_x  ) {
			x0 = min_x;
			x1 = min_x;
		}
		if(  x0 > max_x && x1 > max_x  ) {
			x0 = max_x;
			x1 = max_x;
		}
		/*
		xt = t * ( x1 - x0 ) + x0
		yt = t * ( y1 - y0 ) + y0
		*/
	}
	else if(  _x0 != _x1  ) {
		if(  _x0 < _x1  ) {
			x0 = min_x;
			x1 = max_x;
			dir0 = 3;
			dir1 = 1;
		}
		else {
			x0 = max_x;
			x1 = min_x;
			dir0 = 1;
			dir1 = 3;
		}
		if(  y0 < min_y && y1 < min_y  ) {
			y0 = min_y;
			y1 = min_y;
		}
		if(  y0 > max_y && y1 > max_y  ) {
			y0 = max_y;
			y1 = max_y;
		}
	}
	else if(  _y0 != _y1  ) {
		if(  _y0 < _y1  ) {
			y0 = min_y;
			y1 = max_y;
			dir0 = 0;
			dir1 = 2;
		}
		else {
			y0 = max_y;
			y1 = min_y;
			dir0 = 2;
			dir1 = 0;
		}
		if(  x0 < min_x && x1 < min_x  ) {
			x0 = min_x;
			x1 = min_x;
		}
		if(  x0 > max_x && x1 > max_x  ) {
			x0 = max_x;
			x1 = max_x;
		}
	}
	else {
		return;
	}
	if(  dir0 == dir1  ) {
		return;
	}

	if(  !vertices.empty()  ) {
		vertices.emplace_back( vertices.back() );
		if(  vertices.size() % 2 == 0  ) {
			vertices.emplace_back( vertices.back() );
		}
		vertices.emplace_back( make_GLvec2s( x0, y0 ) );
	}
	//okay. each point is on one of the boundaries.
	//put out the original edge
	vertices.emplace_back( make_GLvec2s( x0, y0 ) );
	vertices.emplace_back( make_GLvec2s( x1, y1 ) );
	//then follow the edges alternatingly counterclockwise and clockwise.
	//maximum count is 5.
	while(  dir0 != dir1  ) {
		switch( dir0 ) {
		case 0:
			dir0 = 3;
			vertices.emplace_back( make_GLvec2s( min_x, min_y ) );
			break;
		case 1:
			dir0--;
			vertices.emplace_back( make_GLvec2s( max_x, min_y ) );
			break;
		case 2:
			dir0--;
			vertices.emplace_back( make_GLvec2s( max_x, max_y ) );
			break;
		case 3:
			dir0--;
			vertices.emplace_back( make_GLvec2s( min_x, max_y ) );
			break;
		}
		if(  dir0 == dir1  ) {
			break;
		}
		switch( dir1 ) {
		case 0:
			dir1++;
			vertices.emplace_back( make_GLvec2s( max_x, min_y ) );
			break;
		case 1:
			dir1++;
			vertices.emplace_back( make_GLvec2s( max_x, max_y ) );
			break;
		case 2:
			dir1++;
			vertices.emplace_back( make_GLvec2s( min_x, max_y ) );
			break;
		case 3:
			dir1 = 0;
			vertices.emplace_back( make_GLvec2s( min_x, min_y ) );
			break;
		}
	}
}

static void build_stencil(int min_x, int min_y, int max_x, int max_y,
                          constant_clipping_info_t const &cr)
{
	std::vector<GLvec2s> vertices;

	vertices.emplace_back( make_GLvec2s( min_x, min_y ) );
	vertices.emplace_back( make_GLvec2s( max_x, min_y ) );
	vertices.emplace_back( make_GLvec2s( min_x, max_y ) );
	vertices.emplace_back( make_GLvec2s( max_x, max_y ) );

	glStencilFunc( GL_ALWAYS, 0, 1 );

	glBufferData( GL_ARRAY_BUFFER, vertices.size() * sizeof(GLvec2s), vertices.data(), GL_DYNAMIC_DRAW );

	glDrawArrays( GL_TRIANGLE_STRIP, 0, vertices.size() );

	vertices.clear();

	for(  uint8 i = 0;  i < MAX_POLY_CLIPS;  i++  ) {
		if(  ( cr.poly_active & ( 1 << i ) ) != 0  ) {
			cr.poly_clips[i].build_stencil( vertices, min_x, min_y, max_x, max_y );
		}
	}

	if(  !vertices.empty()  ) {
		glStencilFunc( GL_ALWAYS, 1, 1 );

		glBufferData( GL_ARRAY_BUFFER, vertices.size() * sizeof(GLvec2s), vertices.data(), GL_DYNAMIC_DRAW );

		glDrawArrays( GL_TRIANGLE_STRIP, 0, vertices.size() );
	}
}

/*
 * Add clipping line through (x0,y0) and (x1,y1)
 * with associated ribi
 * if ribi & 16 then non-convex clipping.
 */
static void simgraphgl_add_poly_clip(int x0,int y0, int x1, int y1, int ribi  CLIP_NUM_DEF)
{
	if(  CR.number_of_clips < MAX_POLY_CLIPS  ) {
		CR.poly_clips[CR.number_of_clips].clip_from_to( x0, y0, x1, y1, ribi & 16 );
		CR.clip_ribi[CR.number_of_clips] = ribi & 15;
		CR.number_of_clips++;
	}
}


/*
 * Clears all clipping lines
 */
static void simgraphgl_clear_all_poly_clip(CLIP_NUM_DEF0)
{
	CR.number_of_clips = 0;
	CR.active_ribi = 15; // set all to active
}


/*
 * Activates clipping lines associated with ribi
 * ie if clip_ribi[i] & active_ribi
 */
static void simgraphgl_activate_ribi_clip(int ribi  CLIP_NUM_DEF)
{
	CR.active_ribi = ribi;
}



// ------------------------------ dirty tile stuff --------------------------------


/**
 * Mark tile as dirty, with clipping
 */
static void simgraphgl_mark_rect_dirty_wc(scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2)
{
	(void)x1;
	(void)y1;
	(void)x2;
	(void)y2;
}


static void simgraphgl_mark_rect_dirty_clip(scr_coord_val x1, scr_coord_val y1, scr_coord_val x2, scr_coord_val y2  CLIP_NUM_DEF)
{
	(void)x1;
	(void)y1;
	(void)x2;
	(void)y2;
	(void)CR;
}


/**
 * Mark the whole screen as dirty.
 *
 */
static void simgraphgl_mark_screen_dirty()
{
}


/**
 * the area of this image need update
 */
static void simgraphgl_mark_img_dirty(image_id image, scr_coord_val xp, scr_coord_val yp)
{
	(void)image;
	(void)xp;
	(void)yp;
	//this is used to notify where the screen space needs to be updated
	//after something else was removed that drew on top.
}


// ------------------------- rendering images for display --------------------------------

/*
 * Simutrans caches player colored images, to allow faster drawing of them
 * They are derived from a base image, which may need zooming too
 */

void set_zoom_factor(int z)
{
	// do not zoom beyond 4 pixels
	if(  ( g_simgraphgl.base_tile_raster_width * g_simgraphgl.zoom_num[z] ) / g_simgraphgl.zoom_den[z] > 4  ) {
		zoom_factor = z;
		g_simgraphgl.tile_raster_width = ( g_simgraphgl.base_tile_raster_width * g_simgraphgl.zoom_num[zoom_factor] ) / g_simgraphgl.zoom_den[zoom_factor];
		dbg->message( "set_zoom_factor()", "Zoom level now %d (%i/%i)", zoom_factor, g_simgraphgl.zoom_num[zoom_factor], g_simgraphgl.zoom_den[zoom_factor] );
	}
}


static int simgraphgl_zoom_factor_up()
{
	// zoom out, if size permits
	if(  zoom_factor > 0  ) {
		set_zoom_factor( zoom_factor - 1 );
		return true;
	}
	return false;
}


static int simgraphgl_zoom_factor_down()
{
	if(  zoom_factor < MAX_ZOOM_FACTOR  ) {
		set_zoom_factor( zoom_factor + 1 );
		return true;
	}
	return false;
}

static void setupCombinedShader()
{
	glUseProgram( combined_program );

	//the rest should be vertex attributes.

	glEnable( GL_BLEND );
	glBlendFunc( GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA );
	glEnable( GL_DEPTH_TEST );
	glDepthFunc( GL_GREATER );

	glBindBuffer( GL_ELEMENT_ARRAY_BUFFER, gl_indices_buffer_name );
	glBindBuffer( GL_ARRAY_BUFFER, gl_vertices_buffer_name );

	glEnableVertexAttribArray( combined_a_position_Location );
	glVertexAttribPointer( combined_a_position_Location, 3, GL_SHORT, GL_FALSE, sizeof(CombinedVertex), (void *)offsetof( CombinedVertex, vertex ) );
	glEnableVertexAttribArray( combined_a_alpha_coord_Location );
	glVertexAttribPointer( combined_a_alpha_coord_Location, 2, GL_FLOAT, GL_FALSE, sizeof(CombinedVertex), (void *)offsetof( CombinedVertex, alphacoord ) );
	glEnableVertexAttribArray( combined_a_color_coord_Location );
	glVertexAttribPointer( combined_a_color_coord_Location, 2, GL_FLOAT, GL_FALSE, sizeof(CombinedVertex), (void *)offsetof( CombinedVertex, texcoord ) );
	glEnableVertexAttribArray( combined_a_color_Location );
	glVertexAttribPointer( combined_a_color_Location, 4, GL_FLOAT, GL_FALSE, sizeof(CombinedVertex), (void *)offsetof( CombinedVertex, color ) );
	glEnableVertexAttribArray( combined_a_alphaMask_Location );
	glVertexAttribPointer( combined_a_alphaMask_Location, 4, GL_FLOAT, GL_FALSE, sizeof(CombinedVertex), (void *)offsetof( CombinedVertex, alpha ) );
}

static void setupStencilShader()
{
	glUseProgram( stencil_program );

	//the rest should be vertex attributes.

	glBindBuffer( GL_ARRAY_BUFFER, gl_stencil_vertices_buffer_name );

	glEnableVertexAttribArray( stencil_a_position_Location );
	glVertexAttribPointer( stencil_a_position_Location, 2, GL_SHORT,
	                       GL_FALSE, sizeof(GLvec2s), (void *)0 );
}

static void setupCopyShader()
{

	glUseProgram( copy_program );

	//the rest should be vertex attributes.

	glDisable( GL_BLEND );
	glDisable( GL_DEPTH_TEST );

	glBindBuffer( GL_ARRAY_BUFFER, gl_copy_vertices_buffer_name );

	glEnableVertexAttribArray( copy_a_position_Location );
	glVertexAttribPointer( copy_a_position_Location, 2, GL_FLOAT, GL_FALSE, sizeof(CopyVertex), (void *)offsetof( CopyVertex, vx1 ) );
	glEnableVertexAttribArray( copy_a_color_coord_Location );
	glVertexAttribPointer( copy_a_color_coord_Location, 2, GL_FLOAT, GL_FALSE, sizeof(CopyVertex), (void *)offsetof( CopyVertex, tx1 ) );
}

static void disableCombinedShader()
{
	glDisableVertexAttribArray( combined_a_position_Location );
	glDisableVertexAttribArray( combined_a_alpha_coord_Location );
	glDisableVertexAttribArray( combined_a_color_coord_Location );
	glDisableVertexAttribArray( combined_a_color_Location );
	glDisableVertexAttribArray( combined_a_alphaMask_Location );

	glUseProgram( 0 );
	glDisable( GL_DEPTH_TEST );
}

static void disableStencilShader()
{
	glDisableVertexAttribArray( stencil_a_position_Location );

	glUseProgram( 0 );
}

static void disableCopyShader()
{
	glDisableVertexAttribArray( copy_a_position_Location );
	glDisableVertexAttribArray( copy_a_color_coord_Location );

	glUseProgram( 0 );
}

static void runDrawCommand(DrawCommand const &cmd, GLint vertex_first, GLint vertex_count)
{
	if(  cmd.key.cr.poly_active != 0  ) {
		disableCombinedShader();

		setupStencilShader();

		glColorMask( 0, 0, 0, 0 );
		glEnable( GL_STENCIL_TEST );
		glStencilOp( GL_KEEP, GL_KEEP, GL_REPLACE );

		build_stencil( cmd.min_x, cmd.min_y, cmd.max_x, cmd.max_y, cmd.key.cr );

		glColorMask( 1, 1, 1, 1 );

		disableStencilShader();

		setupCombinedShader();

		glStencilOp( GL_KEEP, GL_KEEP, GL_KEEP );
		glStencilFunc( GL_NOTEQUAL, 1, 1 );
	}

	if(  cmd.key.uses_tex  ) {
		glActiveTextureARB( GL_TEXTURE0_ARB );
		assert( !isValidTexname( cmd.key.tex ) ||
		        gltexFromTexname( cmd.key.tex ) != 0 );
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( cmd.key.tex ) );
	}
	if(  cmd.key.uses_rgbmap_tex  ) {
		glActiveTextureARB( GL_TEXTURE1_ARB );
		assert( !isValidTexname( cmd.key.rgbmap_tex ) ||
		        gltexFromTexname( cmd.key.rgbmap_tex ) != 0 );
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( cmd.key.rgbmap_tex ) );
	}
	if(  cmd.key.uses_alphatex  ) {
		glActiveTextureARB( GL_TEXTURE2_ARB );
		assert( !isValidTexname( cmd.key.alphatex ) ||
		        gltexFromTexname( cmd.key.alphatex ) != 0 );
		glBindTexture( GL_TEXTURE_2D, gltexFromTexname( cmd.key.alphatex ) );
	}

	glDrawElements( GL_TRIANGLE_STRIP, vertex_count, GL_UNSIGNED_SHORT, (void *)(uintptr_t)( vertex_first * sizeof(GLushort) ) );

	if(  cmd.key.cr.poly_active != 0  ) {
		glDisable( GL_STENCIL_TEST );
		glStencilFunc( GL_ALWAYS, 1, 1 );
	}
}

namespace std
{
template<> struct hash< clip_dimension >
{
	std::size_t operator()(clip_dimension const &k) const noexcept
	{
		//clip_dimension is fully packed and multiples of 2*4 bytes so we use
		//std::size_t sized chunks of the actual struct to hash
		std::size_t h = 0;
		std::size_t const *kp = (std::size_t const *)&k;
		for(  unsigned i = 0;
		                i < sizeof(clip_dimension) / sizeof(std::size_t);
		                i++  ) {
			h += kp[i];
			h = h * 8 + ( h >> 20 );
		}
		return h;
	}
};
template<> struct hash< simgraphgl::clip_line_t >
{
	std::size_t operator()(simgraphgl::clip_line_t const &k) const noexcept
	{
		std::size_t h = k.hash();
		return h;
	}
};
template<> struct hash< simgraphgl::constant_clipping_info_t >
{
	std::size_t operator()(simgraphgl::constant_clipping_info_t const &k) const noexcept
	{
		std::size_t h = 0;
		h += k.poly_active;
		if(  k.poly_active != 0  ) {
			for(  int i = 0;  i < MAX_POLY_CLIPS;  i++  ) {
				if(  !(k.poly_active & (1 << i))  ) {
					continue;
				}
				h = h * 8 + (h >> 20);
				h += hash< simgraphgl::clip_line_t > {}( k.poly_clips[i] );
			}
		}
		return h;
	}
};
template<> struct hash< DrawCommandKey >
{
	std::size_t operator()(DrawCommandKey const &k) const noexcept
	{
		std::size_t h = 0;
#ifdef MULTI_THREAD
		h += k.alphatex.page;
		h = h * 8 + (h >> 20);
		h += k.alphatex.atlas;
#else
		h += gltexFromTexname( k.alphatex );
#endif
		h = h * 8 + (h >> 20);
#ifdef MULTI_THREAD
		h += k.rgbmap_tex.page;
		h = h * 8 + (h >> 20);
		h += k.rgbmap_tex.atlas;
#else
		h += gltexFromTexname( k.rgbmap_tex );
#endif
		h = h * 8 + (h >> 20);
#ifdef MULTI_THREAD
		h += k.tex.page;
		h = h * 8 + (h >> 20);
		h += k.tex.atlas;
#else
		h += gltexFromTexname( k.tex );
#endif
		h = h * 8 + (h >> 20);
		h += k.uses_alphatex;
		h = h * 8 + (h >> 20);
		h += k.uses_rgbmap_tex;
		h = h * 8 + (h >> 20);
		h += k.uses_tex;
		h = h * 8 + (h >> 20);
		h += hash< simgraphgl::constant_clipping_info_t >{}( k.cr );
		return h;
	}
};
}

struct DrawCommandList {
	//for stencil
	scr_coord_val min_x;
	scr_coord_val min_y;
	scr_coord_val max_x;
	scr_coord_val max_y;
	DrawCommandList() {}
	std::vector< CombinedVertex4 > vertices;
	void clear()
	{
		vertices.clear();
	}
	//assumes vx1<vx2,vy1<vy1.
	//[vta][xy][12] define corners of rectangles.
	void addDrawCommand(scr_coord_val vx1, scr_coord_val vy1,
	                    scr_coord_val vx2, scr_coord_val vy2,
	                    scr_coord_val vz,
	                    GLfloat tx1, GLfloat ty1,
	                    GLfloat tx2, GLfloat ty2,
	                    GLfloat ax1, GLfloat ay1,
	                    GLfloat ax2, GLfloat ay2,
	                    GLcolorf alpha, GLcolorf color)
	{

		if(  vertices.empty()  ) {
			max_x = vx2;
			max_y = vy2;
			min_x = vx1;
			min_y = vy1;
		}
		else {
			if(  max_x < vx2  ) {
				max_x = vx2;
			}
			if(  max_y < vy2  ) {
				max_y = vy2;
			}
			if(  min_x > vx1  ) {
				min_x = vx1;
			}
			if(  min_y > vy1  ) {
				min_y = vy1;
			}
		}

		CombinedVertex4 cv4 = { {
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx1, ty1 ),
					makeVec2f( ax1, ay1 ),
					makeVec3s( vx1, vy1, vz )
				},
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx2, ty1 ),
					makeVec2f( ax2, ay1 ),
					makeVec3s( vx2, vy1, vz )
				},
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx1, ty2 ),
					makeVec2f( ax1, ay2 ),
					makeVec3s( vx1, vy2, vz )

				},
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx2, ty2 ),
					makeVec2f( ax2, ay2 ),
					makeVec3s( vx2, vy2, vz )
				}
			}
		};

		vertices.emplace_back( std::move( cv4 ) );
	}
	//the same as the above, but less performant due to less
	//assumptions. allows to independently define each of the
	//quads corners position. if you need a tri, make
	//v[xy]4 = v[xy]2 and fill [vta][xy][123] to your liking.
	//(you can also make v[xy]3 = v[xy]1 and fill [vta][xy][234]
	//if you roll that way)
	//the coordinates of the first tri (123) are clockwise
	//in the x left to right, y top to bottom coordinate system
	//used by simutrans. the second tri (234) coordinates are ccw.
	void addDrawCommand(scr_coord_val vx1, scr_coord_val vy1,
	                    scr_coord_val vx2, scr_coord_val vy2,
	                    scr_coord_val vx3, scr_coord_val vy3,
	                    scr_coord_val vx4, scr_coord_val vy4,
	                    scr_coord_val vz,
	                    GLfloat tx1, GLfloat ty1,
	                    GLfloat tx2, GLfloat ty2,
	                    GLfloat tx3, GLfloat ty3,
	                    GLfloat tx4, GLfloat ty4,
	                    GLfloat ax1, GLfloat ay1,
	                    GLfloat ax2, GLfloat ay2,
	                    GLfloat ax3, GLfloat ay3,
	                    GLfloat ax4, GLfloat ay4,
	                    GLcolorf alpha, GLcolorf color)
	{
		if(  vertices.empty()  ) {
			max_x = vx2;
			max_y = vy2;
			min_x = vx1;
			min_y = vy1;
		}

		if(  max_x < vx1  ) {
			max_x = vx1;
		}
		if(  max_x < vx2  ) {
			max_x = vx2;
		}
		if(  max_x < vx3  ) {
			max_x = vx3;
		}
		if(  max_x < vx4  ) {
			max_x = vx4;
		}
		if(  max_y < vy1  ) {
			max_y = vy1;
		}
		if(  max_y < vy2  ) {
			max_y = vy2;
		}
		if(  max_y < vy3  ) {
			max_y = vy3;
		}
		if(  max_y < vy4  ) {
			max_y = vy4;
		}
		if(  min_x > vx1  ) {
			min_x = vx1;
		}
		if(  min_x > vx2  ) {
			min_x = vx2;
		}
		if(  min_x > vx3  ) {
			min_x = vx3;
		}
		if(  min_x > vx4  ) {
			min_x = vx4;
		}
		if(  min_y > vy1  ) {
			min_y = vy1;
		}
		if(  min_y > vy2  ) {
			min_y = vy2;
		}
		if(  min_y > vy3  ) {
			min_y = vy3;
		}
		if(  min_y > vy4  ) {
			min_y = vy4;
		}

		CombinedVertex4 cv4 = { {
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx1, ty1 ),
					makeVec2f( ax1, ay1 ),
					makeVec3s( vx1, vy1, vz )
				},
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx2, ty2 ),
					makeVec2f( ax2, ay2 ),
					makeVec3s( vx2, vy2, vz )
				},
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx3, ty3 ),
					makeVec2f( ax3, ay3 ),
					makeVec3s( vx3, vy3, vz )

				},
				{
					toVec4( alpha ), toVec4( color ),
					makeVec2f( tx4, ty4 ),
					makeVec2f( ax4, ay4 ),
					makeVec3s( vx4, vy4, vz )
				}
			}
		};

		vertices.emplace_back( std::move( cv4 ) );
	}
};

struct DrawCommandBatch
{
#ifdef MULTI_THREAD
	pthread_mutex_t ordered_mutex = PTHREAD_MUTEX_INITIALIZER;
	pthread_rwlock_t ordered_list_rwlock = PTHREAD_RWLOCK_INITIALIZER;
#define DCB_UNORDERED_ARRAY_SUFFIX [MAX_THREADS]
#define DCB_UNORDERED_ARRAY_INDEX(i) [i]
#else
#define DCB_UNORDERED_ARRAY_SUFFIX
#define DCB_UNORDERED_ARRAY_INDEX(i)
#endif
	std::unordered_map< DrawCommandKey, DrawCommandList> unused_unordered_list
	DCB_UNORDERED_ARRAY_SUFFIX;
	std::unordered_map< DrawCommandKey, DrawCommandList> unordered_list
	DCB_UNORDERED_ARRAY_SUFFIX;
	std::vector< std::pair< DrawCommandKey, DrawCommandList> > ordered_list;
	int ordered_list_pos;
	DrawCommandBatch() : ordered_list_pos(-1) {}
	void clear()
	{
#ifdef MULTI_THREAD
		for(  unsigned int i = 0; i < MAX_THREADS; i++  ) {
#endif
			unused_unordered_list DCB_UNORDERED_ARRAY_INDEX( i ) = std::move( unordered_list DCB_UNORDERED_ARRAY_INDEX( i ) );
			for(  auto &l : unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(i)  ) {
				l.second.clear();
			}
#ifdef MULTI_THREAD
		}
#endif
		ordered_list_pos = -1;
		for(  auto &l : ordered_list  ) {
			l.second.clear();
		}
	}
	void addDrawCommand(DrawCommandKey const &key,
	                    scr_coord_val vx1, scr_coord_val vy1,
	                    scr_coord_val vx2, scr_coord_val vy2,
	                    scr_coord_val vz,
	                    GLfloat tx1, GLfloat ty1,
	                    GLfloat tx2, GLfloat ty2,
	                    GLfloat ax1, GLfloat ay1,
	                    GLfloat ax2, GLfloat ay2,
	                    GLcolorf alpha, GLcolorf color
	                    CLIP_NUM_DEF)
	{
		//non-binary alpha may be produced when:
		//alpha.a is not zero or alpha.a is not 1
		//alpha.rgb is non-zero
		if(  ( alpha.r == 0 || alpha.r == 1 ) &&
		                ( alpha.g == 0 || alpha.g == 1 ) &&
		                ( alpha.b == 0 || alpha.b == 1 ) &&
		                ( alpha.a == 0 || alpha.a == 1 )  ) {
			auto it = unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num).find(key);
			if(  it != unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num).end()  ) {
				unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num)[key] = std::move( it->second );
				unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num).erase( it );
			}
			unordered_list DCB_UNORDERED_ARRAY_INDEX( clip_num )[key].addDrawCommand(
			                                vx1, vy1, vx2, vy2,
			                                vz,
			                                tx1, ty1, tx2, ty2,
			                                ax1, ay1, ax2, ay2,
			                                alpha, color );
		}
		else {
			MUTEX_LOCK( ordered_mutex );

			if(  ordered_list_pos == -1 ||
				ordered_list[ordered_list_pos].first != key  ) {
				ordered_list_pos++;
				if(  (int)ordered_list.size() <= ordered_list_pos  ) {
					ordered_list.resize( ordered_list_pos + 1 );
				}
				ordered_list[ordered_list_pos].first = key;
			}
			ordered_list[ordered_list_pos].second.addDrawCommand(
			                                vx1, vy1, vx2, vy2,
			                                vz,
			                                tx1, ty1, tx2, ty2,
			                                ax1, ay1, ax2, ay2,
			                                alpha, color );

			MUTEX_UNLOCK( ordered_mutex );
		}
	}
	void addDrawCommand(DrawCommandKey const &key,
	                    scr_coord_val vx1, scr_coord_val vy1,
	                    scr_coord_val vx2, scr_coord_val vy2,
	                    scr_coord_val vx3, scr_coord_val vy3,
	                    scr_coord_val vx4, scr_coord_val vy4,
	                    scr_coord_val vz,
	                    GLfloat tx1, GLfloat ty1,
	                    GLfloat tx2, GLfloat ty2,
	                    GLfloat tx3, GLfloat ty3,
	                    GLfloat tx4, GLfloat ty4,
	                    GLfloat ax1, GLfloat ay1,
	                    GLfloat ax2, GLfloat ay2,
	                    GLfloat ax3, GLfloat ay3,
	                    GLfloat ax4, GLfloat ay4,
	                    GLcolorf alpha, GLcolorf color
	                    CLIP_NUM_DEF)
	{
		//non-binary alpha may be produced when:
		//alpha.a is not zero or alpha.a is not 1
		//alpha.rgb is non-zero
		if(  ( alpha.r == 0 || alpha.r == 1 )  &&
		                ( alpha.g == 0 || alpha.g == 1 ) &&
		                ( alpha.b == 0 || alpha.b == 1 ) &&
		                ( alpha.a == 0 || alpha.a == 1 )  ) {
			auto it = unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num).find(key);
			if(  it != unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num).end()  ) {
				unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num)[key] = std::move( it->second );
				unused_unordered_list DCB_UNORDERED_ARRAY_INDEX(clip_num).erase( it );
			}
			unordered_list DCB_UNORDERED_ARRAY_INDEX( clip_num )[key].addDrawCommand(
			                                vx1, vy1, vx2, vy2,
			                                vx3, vy3, vx4, vy4,
			                                vz,
			                                tx1, ty1, tx2, ty2,
			                                tx3, ty3, tx4, ty4,
			                                ax1, ay1, ax2, ay2,
			                                ax3, ay3, ax4, ay4,
			                                alpha, color );
		}
		else {
			MUTEX_LOCK( ordered_mutex );

			if(  ordered_list_pos == -1 ||
				ordered_list[ordered_list_pos].first != key  ) {
				ordered_list_pos++;
				if(  (int)ordered_list.size() <= ordered_list_pos  ) {
					ordered_list.resize( ordered_list_pos + 1 );
				}
				ordered_list[ordered_list_pos].first = key;
			}
			ordered_list[ordered_list_pos].second.addDrawCommand(
			                                vx1, vy1, vx2, vy2,
			                                vx3, vy3, vx4, vy4,
			                                vz,
			                                tx1, ty1, tx2, ty2,
			                                tx3, ty3, tx4, ty4,
			                                ax1, ay1, ax2, ay2,
			                                ax3, ay3, ax4, ay4,
			                                alpha, color );

			MUTEX_UNLOCK( ordered_mutex );
		}
	}
};

struct DrawCommandBatches
{
#ifdef MULTI_THREAD
	pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
	pthread_rwlock_t batches_rwlock = PTHREAD_RWLOCK_INITIALIZER;
#endif
#undef POS_UPDATE_METHOD_CMPXCHG
#define POS_UPDATE_METHOD_FETCHADD
#undef POS_UPDATE_METHOD_LOCKED
#ifdef POS_UPDATE_METHOD_LOCKED
	unsigned int _batchesPos;
	int zpos;
#endif
#if defined(POS_UPDATE_METHOD_CMPXCHG) || defined(POS_UPDATE_METHOD_FETCHADD)
	std::atomic<unsigned int> pos;
#endif
	std::vector< DrawCommandBatch > batches;

	//for having multithreaded batch accumulation, we would need
	//to know when the drawing commands expect a consistent
	//combined display. otherwise, once it does, we have
	//uncommited draws hanging around while getting
	//draws that should happen on top of them, but due to
	//independent z-order, the drawing order is undefined.
	//so, at the very least, a common zpos is required.
	//there may be merit in running the actual addition in parallel,
	//but we have to do an r/w lock for adding another batch.

	DrawCommandBatches()
#if defined(POS_UPDATE_METHOD_CMPXCHG) || defined(POS_UPDATE_METHOD_FETCHADD)
		: pos( 0 )
#endif
	{
	}
	unsigned int batchesPos() {
#ifdef POS_UPDATE_METHOD_CMPXCHG
		unsigned int my_pos = pos;
		return my_pos >> 16;
#endif
#ifdef POS_UPDATE_METHOD_FETCHADD
		unsigned int my_pos = pos;
		return my_pos / 65535;
#endif
#ifdef POS_UPDATE_METHOD_LOCKED
		return _batchesPos;
#endif
	}
	void clear()
	{
		for(  auto &b : batches  ) {
			b.clear();
		}
#if defined(POS_UPDATE_METHOD_CMPXCHG) || defined(POS_UPDATE_METHOD_FETCHADD)
		pos = 0;
#endif
#ifdef POS_UPDATE_METHOD_LOCKED
		_batchesPos = 0;
		zpos = -32767;
#endif
	}
	void getNextBatchesPosAndZpos(unsigned int &my_batchesPos, int &my_zpos) {
#ifdef POS_UPDATE_METHOD_CMPXCHG
		while(  true  ) {
			unsigned int my_pos = pos;
			my_batchesPos = my_pos >> 16;
			my_zpos = (int)( my_pos & 0xffff ) - 32767;
			unsigned int new_batchesPos;
			int new_zpos;
			if(  my_zpos >= 32767  ) {
				new_zpos = -32767;
				new_batchesPos = my_batchesPos + 1;
			}
			else {
				new_batchesPos = my_batchesPos;
				new_zpos = my_zpos + 1;
			}
			unsigned int new_pos = ( new_batchesPos << 16 ) |
			                       ( ( ( unsigned )( new_zpos + 32767 ) ) & 0xffff );
			if(  pos.compare_exchange_weak( my_pos, new_pos, std::memory_order_seq_cst, std::memory_order_relaxed )  ) {
				break;
			}
		}
#endif
#ifdef POS_UPDATE_METHOD_FETCHADD
		unsigned int my_pos = pos.fetch_add( 1 );
		my_batchesPos = my_pos / 65535;
		my_zpos = ( my_pos % 65535 ) - 32767;
#endif
#ifdef POS_UPDATE_METHOD_LOCKED
		MUTEX_LOCK( mutex );

		my_batchesPos = _batchesPos;
		my_zpos = zpos;
		if(  my_zpos >= 32767  ) {
			zpos = -32767;
			_batchesPos = my_batchesPos + 1;
		}
		else {
			zpos = my_zpos + 1;
		}

		MUTEX_UNLOCK( &mutex );
#endif

		//his does not depend on the above, the my_* are already
		//decided and final. we only prepare batches to be able
		//to deliver the given index.
		if(  batches.size() <= my_batchesPos  ) {
#ifdef MULTI_THREAD
			pthread_rwlock_wrlock( &batches_rwlock );
			//recheck since someone else may have changed size
			if(  batches.size() <= my_batchesPos  ) {
#endif
				batches.resize( my_batchesPos + 1 );
#ifdef MULTI_THREAD
			}
			pthread_rwlock_unlock( &batches_rwlock );
#endif
		}
	}

	void addDrawCommand(DrawCommandKey const &key,
	                    scr_coord_val vx1, scr_coord_val vy1,
	                    scr_coord_val vx2, scr_coord_val vy2,
	                    GLfloat tx1, GLfloat ty1,
	                    GLfloat tx2, GLfloat ty2,
	                    GLfloat ax1, GLfloat ay1,
	                    GLfloat ax2, GLfloat ay2,
	                    GLcolorf alpha, GLcolorf color
	                    CLIP_NUM_DEF)
	{
		unsigned int my_batchesPos;
		int my_zpos;
		getNextBatchesPosAndZpos( my_batchesPos, my_zpos );
#ifdef MULTI_THREAD
		pthread_rwlock_rdlock( &batches_rwlock );
#endif
		batches[my_batchesPos].addDrawCommand( key,
		                                       vx1, vy1, vx2, vy2,
		                                       my_zpos,
		                                       tx1, ty1, tx2, ty2,
		                                       ax1, ay1, ax2, ay2,
		                                       alpha, color
		                                       CLIP_NUM_PAR
		                                     );
#ifdef MULTI_THREAD
		pthread_rwlock_unlock( &batches_rwlock );
#endif
	}
	void addDrawCommand(DrawCommandKey const &key,
	                    scr_coord_val vx1, scr_coord_val vy1,
	                    scr_coord_val vx2, scr_coord_val vy2,
	                    scr_coord_val vx3, scr_coord_val vy3,
	                    scr_coord_val vx4, scr_coord_val vy4,
	                    GLfloat tx1, GLfloat ty1,
	                    GLfloat tx2, GLfloat ty2,
	                    GLfloat tx3, GLfloat ty3,
	                    GLfloat tx4, GLfloat ty4,
	                    GLfloat ax1, GLfloat ay1,
	                    GLfloat ax2, GLfloat ay2,
	                    GLfloat ax3, GLfloat ay3,
	                    GLfloat ax4, GLfloat ay4,
	                    GLcolorf alpha, GLcolorf color
	                    CLIP_NUM_DEF)
	{
		unsigned int my_batchesPos;
		int my_zpos;
		getNextBatchesPosAndZpos( my_batchesPos, my_zpos );
#ifdef MULTI_THREAD
		pthread_rwlock_rdlock( &batches_rwlock );
#endif
		batches[my_batchesPos].addDrawCommand( key,
		                                       vx1, vy1, vx2, vy2,
		                                       vx3, vy3, vx4, vy4,
		                                       my_zpos,
		                                       tx1, ty1, tx2, ty2,
		                                       tx3, ty3, tx4, ty4,
		                                       ax1, ay1, ax2, ay2,
		                                       ax3, ay3, ax4, ay4,
		                                       alpha, color
		                                       CLIP_NUM_PAR
		                                     );
#ifdef MULTI_THREAD
		pthread_rwlock_unlock( &batches_rwlock );
#endif
	}
};
static DrawCommandBatches drawCommandBatches;

static void flushDrawCommands(DrawCommandKey const &key,
                              DrawCommandList const &list,
                              CombinedVertex4  const *vertices,
                              size_t cmd_count)
{
	//when keeping the buffer around, we want GL_DYNAMIC_DRAW.
	glBufferData( GL_ARRAY_BUFFER, cmd_count * sizeof(CombinedVertex4), vertices, GL_DYNAMIC_DRAW );

	DrawCommand cmd;
	cmd.key = key;
	cmd.max_x = list.max_x;
	cmd.max_y = list.max_y;
	cmd.min_x = list.min_x;
	cmd.min_y = list.min_y;
	runDrawCommand( cmd, 0, cmd_count * 6 - 2 );
}

#ifdef MULTI_THREAD
static void upgradeTexname(TextureAtlas_Texname &tex) {
	if(  !isValidTexname(tex) || gltexFromTexname( tex ) != 0  ) {
		return;
	}
	switch( tex.atlas )
	{
	case CHARATLASID:
		charatlas.updateTexname( tex );
		break;
	case RGBAATLASID:
		rgbaatlas.updateTexname( tex );
		break;
	case RGBMAPATLASID:
		rgbmap_cache.updateTexname( tex );
		break;
	case ARRAYATLASID:
		arrayatlas.updateTexname( tex );
		break;
	default:
		assert( false );
	}
	assert( gltexFromTexname( tex ) != 0 );
}
#endif

static void flushDrawCommands()
{
#ifdef MULTI_THREAD
	MUTEX_LOCK( drawCommandBatches.mutex );
	bool have_new_tex = false;
	if(  charatlas.realizeTexPages()  ) {
		have_new_tex = true;
	}
	if(  rgbaatlas.realizeTexPages()  ) {
		have_new_tex = true;
	}
	if(  arrayatlas.realizeTexPages()  ) {
		have_new_tex = true;
	}
	if(  rgbmap_cache.realizeTexPages()  ) {
		have_new_tex = true;
	}
	if(  have_new_tex  ) {
		for(  auto &batch : drawCommandBatches.batches  ) {
			for(  unsigned int uoid = 0; uoid < MAX_THREADS; uoid++  ) {
				std::vector< std::pair<simgraphgl::DrawCommandKey, DrawCommandList> > unordered_reinserts;
				for(  auto it = batch.unordered_list DCB_UNORDERED_ARRAY_INDEX( uoid ).begin();
				                it != batch.unordered_list DCB_UNORDERED_ARRAY_INDEX( uoid ).end();  ) {
					if(  ( isValidTexname( it->first.alphatex ) &&
					                gltexFromTexname( it->first.alphatex ) == 0 ) ||
					                ( isValidTexname( it->first.tex ) &&
					                  gltexFromTexname( it->first.tex ) == 0 ) ||
					                ( isValidTexname( it->first.rgbmap_tex ) &&
					                  gltexFromTexname( it->first.rgbmap_tex ) == 0 )  ) {
						DrawCommandKey key = it->first;
						DrawCommandList const &c = it->second;

						upgradeTexname( key.alphatex );
						upgradeTexname( key.tex );
						upgradeTexname( key.rgbmap_tex );

						unordered_reinserts.emplace_back
						( std::make_pair( key, c ) );

						it = batch.unordered_list DCB_UNORDERED_ARRAY_INDEX( uoid ).erase( it );
					}
					else {
						it++;
					}
				}
				batch.unordered_list DCB_UNORDERED_ARRAY_INDEX( uoid ).insert( unordered_reinserts.begin(),
				                unordered_reinserts.end() );
			}
			for(  auto &el : batch.ordered_list  ) {
				DrawCommandKey &key = el.first;

				if(  ( isValidTexname( key.alphatex ) &&
				                gltexFromTexname( key.alphatex ) == 0 ) ||
				                ( isValidTexname( key.tex ) &&
				                  gltexFromTexname( key.tex ) == 0 ) ||
				                ( isValidTexname( key.rgbmap_tex ) &&
				                  gltexFromTexname( key.rgbmap_tex ) == 0 ) ) {
					upgradeTexname( key.alphatex );
					upgradeTexname( key.tex );
					upgradeTexname( key.rgbmap_tex );
				}
			}
		}

		for(  auto &i : images  ) {
			upgradeTexname( i.base_tex );
			upgradeTexname( i.index_tex );
		}

		upgradeTexname( rgbmap_day_night_tex );
		upgradeTexname( rgbmap_all_day_tex );
	}
	charatlas.uploadUploads();
	rgbaatlas.uploadUploads();
	arrayatlas.uploadUploads();
	rgbmap_cache.uploadUploads();
#endif

	//setup uniforms that stay static for the duration of the flush
	//uniforms are properties of the program, not global information like
	//the glVertexAttribPointer information
	glUseProgram( combined_program );
	//this tells opengl which texture object to use
	//these cannot be moved into vertex attributes until
	//bindless textures are available
	glUniform1i( combined_s_texColor_Location, 0 );
	glUniform1i( combined_s_texRGBMap_Location, 1 );
	glUniform1i( combined_s_texAlpha_Location, 2 );
	glUniformMatrix4fv( combined_u_MVP_Location, 1, GL_FALSE, &gl_MVP_mat[0] );

	disableCombinedShader();
	glUseProgram( stencil_program );

	glUniformMatrix4fv( stencil_u_MVP_Location, 1, GL_FALSE, &gl_MVP_mat[0] );

	disableStencilShader();
	setupCombinedShader();

	glClearDepthf( 0.f );

	unsigned int unordered_vertices = 0;
	unsigned int ordered_vertices = 0;
	unsigned int unordered_max_vertices = 0;
	unsigned int ordered_max_vertices = 0;
	//unsigned int batches = 0;
	//unsigned int unordered_lists = 0;
	//unsigned int ordered_lists = 0;
	//unsigned int unordered_used_lists = 0;
	//unsigned int ordered_used_lists = 0;

	for(  unsigned int batchno = 0;
	                batchno <= drawCommandBatches.batchesPos()  &&
	                batchno < drawCommandBatches.batches.size();
	                batchno++  ) {
		auto &batch = drawCommandBatches.batches[batchno];
		glDepthMask( GL_TRUE );
		glClear( GL_DEPTH_BUFFER_BIT );
		glEnable( GL_DEPTH_TEST );
#ifdef MULTI_THREAD
		for(  unsigned int uoid = 0; uoid < MAX_THREADS; uoid++  ) {
#endif
			for(  auto &el : batch.unordered_list DCB_UNORDERED_ARRAY_INDEX( uoid )  ) {
				unsigned vno = 0;
				std::size_t vcount = el.second.vertices.size();
				CombinedVertex4 const *data = el.second.vertices.data();
				while(  vno < vcount  ) {
					unsigned int batch_size = gl_max_commands;
					if(  batch_size > vcount - vno  ) {
						batch_size = vcount - vno;
					}
					flushDrawCommands( el.first, el.second,
					                   data + vno,
					                   batch_size );
					vno += batch_size;
				}
				if(  unordered_max_vertices < vcount  ) {
					unordered_max_vertices = vcount;
				}
				unordered_vertices += vcount;
				/*if(  vcount > 0  ) {
					unordered_used_lists++;
				}
				unordered_lists++;*/
			}
#ifdef MULTI_THREAD
		}
#endif
		glDepthMask( GL_FALSE );
		for(  int i = 0;  i <= batch.ordered_list_pos;  i++  ) {
			auto &el = batch.ordered_list[i];
			unsigned vno = 0;
			std::size_t vcount = el.second.vertices.size();
			CombinedVertex4 const *data = el.second.vertices.data();
			while(  vno < vcount  ) {
				unsigned int batch_size = gl_max_commands;
				if(  batch_size > vcount - vno  ) {
					batch_size = vcount - vno;
				}
				flushDrawCommands( el.first, el.second,
				                   data + vno,
				                   batch_size );
				vno += batch_size;
			}
			if(  ordered_max_vertices < vcount  ) {
				ordered_max_vertices = vcount;
			}
			ordered_vertices += vcount;
			/*if(  vcount > 0  ) {
				ordered_used_lists++;
			}
			ordered_lists++;*/
		}
		//batches++;
	}

	disableCombinedShader();

	glActiveTextureARB( GL_TEXTURE2_ARB );
	glDisable( GL_TEXTURE_2D );
	glActiveTextureARB( GL_TEXTURE1_ARB );
	glDisable( GL_TEXTURE_2D );
	glActiveTextureARB( GL_TEXTURE0_ARB );

	/*printf("flush complete, %d(max %d) unordered, %d(max %d) ordered vertices in %d(%d), %d(%d) lists in %d batches\n",
	       unordered_vertices,unordered_max_vertices,
	       ordered_vertices,ordered_max_vertices,
	       unordered_used_lists, unordered_lists,
	       ordered_used_lists,ordered_lists,batches);*/

	drawCommandBatches.clear();

	MUTEX_UNLOCK( drawCommandBatches.mutex );
}

static void scrollDrawCommands(scr_coord_val /*start_y*/, scr_coord_val /*x_offset*/, scr_coord_val /*h*/)
{
	flushDrawCommands();
}

static void queueDrawCommand(DrawCommandKey const &key,
                             scr_coord_val vx1,
                             scr_coord_val vy1,
                             scr_coord_val vx2,
                             scr_coord_val vy2,
                             GLfloat tx1,
                             GLfloat ty1,
                             GLfloat tx2,
                             GLfloat ty2,
                             GLfloat ax1,
                             GLfloat ay1,
                             GLfloat ax2,
                             GLfloat ay2,
                             GLcolorf alpha,
                             GLcolorf color
                             CLIP_NUM_DEF )
{
#ifdef MULTI_THREAD
	assert( key.tex.sane() );
	assert( key.alphatex.sane() );
#endif
	drawCommandBatches.addDrawCommand( key,
	                                   vx1, vy1, vx2, vy2,
	                                   tx1, ty1, tx2, ty2,
	                                   ax1, ay1, ax2, ay2,
	                                   alpha, color
	                                   CLIP_NUM_PAR );
}

static void queueDrawCommand(DrawCommandKey const &key,
                             scr_coord_val vx1,
                             scr_coord_val vy1,
                             scr_coord_val vx2,
                             scr_coord_val vy2,
                             scr_coord_val vx3,
                             scr_coord_val vy3,
                             scr_coord_val vx4,
                             scr_coord_val vy4,
                             GLfloat tx1,
                             GLfloat ty1,
                             GLfloat tx2,
                             GLfloat ty2,
                             GLfloat tx3,
                             GLfloat ty3,
                             GLfloat tx4,
                             GLfloat ty4,
                             GLfloat ax1,
                             GLfloat ay1,
                             GLfloat ax2,
                             GLfloat ay2,
                             GLfloat ax3,
                             GLfloat ay3,
                             GLfloat ax4,
                             GLfloat ay4,
                             GLcolorf alpha,
                             GLcolorf color
                             CLIP_NUM_DEF )
{
#ifdef MULTI_THREAD
	assert( key.tex.sane() );
	assert( key.alphatex.sane() );
#endif
	drawCommandBatches.addDrawCommand( key,
	                                   vx1, vy1, vx2, vy2, vx3, vy3, vx4, vy4,
	                                   tx1, ty1, tx2, ty2, tx3, ty3, tx4, ty4,
	                                   ax1, ay1, ax2, ay2, ax3, ay3, ax4, ay4,
	                                   alpha, color
	                                   CLIP_NUM_PAR );
}

static void updateRGBMap(TextureAtlas_Texname &tex, PIXVAL *rgbmap, uint64_t code)
{
	tex = rgbmap_cache.getTexture( code );
	if(  isValidTexname( tex )  ) {
		return;
	}
	tex = rgbmap_cache.createTexture( code );

	scr_coord_val w = 256;
	scr_coord_val h = 256;

	std::vector<char> tmp;
	tmp.resize( w * h * sizeof(PIX32) );
	memset( tmp.data(), 0, w * h * sizeof(PIX32) );

	/* the reference for these conversions must be
	 * descriptor/writer/image_writer.cc: pixrgb_to_pixval() */
	PIX32 *dst = (PIX32 *)tmp.data();
	PIXVAL *src = rgbmap;
	/* the rgbmap is converted straight to opaque colors */
	for(  unsigned i = 0; i < RGBMAPSIZE; i++  ) {
		PIXVAL col = *src++;
		dst->R = ( ( ( col & 0xf800 ) * 0x21 ) >> 13 ) & 0xff;
		dst->G = ( ( ( col & 0x07e0 ) * 0x41 ) >> 9 ) & 0xff;
		dst->B = ( ( ( col & 0x001f ) * 0x21 ) >> 2 ) & 0xff;
		dst->A = 0xff;
		dst++;
	}
	/* todo: transparent color handling should be moved to the callers.(still?) */
	/* transparent special colors */
	src = rgbmap + 0x8000;
	dst = ( (PIX32 *)tmp.data() ) + 0x8020;
	for(  unsigned i = 0; i < SPECIAL; i++  ) {
		PIXVAL col = *src++;
		for(  unsigned a = 0; a < 31; a++  ) {
			dst->R = ( ( ( col & 0xf800 ) * 0x21 ) >> 13 ) & 0xff;
			dst->G = ( ( ( col & 0x07e0 ) * 0x41 ) >> 9 ) & 0xff;
			dst->B = ( ( ( col & 0x001f ) * 0x21 ) >> 2 ) & 0xff;
			dst->A = ( a + 1 ) * 255 / 32;
			dst++;
		}
	}
	//these probably are not supported in simgraph16.cc, but image_writer.cc: pixrgb_to_pixval() generates them.
	dst = ( (PIX32 *)tmp.data() ) + 0x8020 + 31 * 31;
	/* regular transparent colors. mapping by replicating bits. */
	for(  unsigned i = 0; i < 0x400; i++  ) {
		//convert from RGB 343 to RGB 555 to index into rgbmap
		int r = ( ( ( i & 0x380 ) * 0x9 ) << 4 ) & 0x7c00;
		int g = ( ( ( i & 0x078 ) * 0x11 ) >> 1 ) & 0x03e0;
		int b = ( ( ( i & 0x007 ) * 0x9 ) >> 1 ) & 0x001f;
		PIXVAL col = rgbmap[r | g | b];
		//convert from RGB 555 to RGB 888, add alpha
		for(  unsigned a = 0; a < 31; a++  ) {
			dst->R = ( ( ( col & 0xf800 ) * 0x21 ) >> 13 ) & 0xff;
			dst->G = ( ( ( col & 0x07e0 ) * 0x41 ) >> 9 ) & 0xff;
			dst->B = ( ( ( col & 0x001f ) * 0x21 ) >> 2 ) & 0xff;
			dst->A = ( a + 1 ) * 255 / 32;
			dst++;
		}
	}

	rgbmap_cache.uploadTextureData( tex,
	                                w, h,
	                                w, 4, GL_RGBA,
	                                GL_RGBA, GL_UNSIGNED_BYTE,
	                                std::move( tmp ) );
}

static TextureAtlas_Texname activate_player_color(sint8 player_nr, bool daynight  CLIP_NUM_DEF)
{
#ifdef MULTI_THREAD
	(void)clip_num;
#endif
	TextureAtlas_Texname rgbmap_current_tex;
	// caches the last settings
	//specialcolormap_all_day is constant
	//specialcolormap_day_night depends on light_level, night_shift
	if(  !daynight  ) {
		rgbmap_current_tex = rgbmap_all_day_tex;
		if(  player_day != player_nr  ) {
			MUTEX_LOCK( rgbmap_mutex );

			int i;
			player_day = player_nr;
			for(  i = 0; i < 8; i++  ) {
				rgbmap_all_day[0x8000 + i] = specialcolormap_all_day[player_offsets[player_day][0] + i];
				rgbmap_all_day[0x8008 + i] = specialcolormap_all_day[player_offsets[player_day][1] + i];
			}
			updateRGBMap( rgbmap_all_day_tex, rgbmap_all_day,
			              0x8000000000000000ULL |
			              player_offsets[player_day][0] |
			              ( player_offsets[player_day][1] << 8 )
			            );
			rgbmap_current_tex = rgbmap_all_day_tex;

			MUTEX_UNLOCK( rgbmap_mutex );
		}
	}
	else {
		rgbmap_current_tex = rgbmap_day_night_tex;
		// changing color table
		if(  player_night != player_nr  ) {
			MUTEX_LOCK( rgbmap_mutex );

			int i;
			player_night = player_nr;
			for(  i = 0; i < 8; i++  ) {
				rgbmap_day_night[0x8000 + i] = specialcolormap_day_night[player_offsets[player_night][0] + i];
				rgbmap_day_night[0x8008 + i] = specialcolormap_day_night[player_offsets[player_night][1] + i];
			}
			updateRGBMap( rgbmap_day_night_tex, rgbmap_day_night,
			              0x4000000000000000ULL |
			              ( ( light_level & 0xffULL ) << 16 ) |
			              ( ( night_shift & 0xffULL ) << 24 ) |
			              player_offsets[player_night][0] |
			              ( player_offsets[player_night][1] << 8 )
			            );
			rgbmap_current_tex = rgbmap_day_night_tex;

			MUTEX_UNLOCK( rgbmap_mutex );
		}
	}
	return rgbmap_current_tex;
}


static image_id simgraphgl_get_image_count()
{
	return images.size();
}


/**
 * Convert base image data to actual image size
 * Uses averages of all sampled points to get the "real" value
 * Blurs a bit
 */
static void rezoom_img(const image_id n)
{
	// may this image be zoomed
	if(  n >= images.size() || images[n].base_h == 0  ) {
		return;
	}
	if(  images[n].flags & FLAG_ZOOMABLE  ) {
		if(  images[n].zoom_den == g_simgraphgl.zoom_den[zoom_factor] &&
		                images[n].zoom_num == g_simgraphgl.zoom_num[zoom_factor]  ) {
			return;
		}
		images[n].zoom_den = g_simgraphgl.zoom_den[zoom_factor];
		images[n].zoom_num = g_simgraphgl.zoom_num[zoom_factor];

		float q = images[n].zoom_num * 1.f / images[n].zoom_den;
		if(  images[n].zoom_num >= images[n].zoom_den  ) {
			//check the denominator is power of two
			if(  ( images[n].zoom_den & ( images[n].zoom_den - 1 ) ) == 0  ) {
				images[n].zoom = q;
			}
			else {
				images[n].zoom = q * ( 33.f / 32.f );
			}
		}
		else {
			/*
				 *
				 *  0.75    1.0416666666667   0.78125     0.03125
				 *  0.625   1.0375            0.6484375   0.0234375
				 *  0.5     1.0625            0.53125     0.03125
				 *  0.375   1.0625            0.3984375   0.0234375
				 *  0.25    1.125             0.28125     0.03125
				 *  0.125   1.125             0.140625    0.015625
				 *
				 */
			if(  images[n].zoom_num * 4 >= images[n].zoom_den  ) {
				images[n].zoom = q + 1.f / 64.f;
			}
			else {
				images[n].zoom = q * ( 17.f / 16.f );
			}
		}
	}
	else {
		images[n].zoom_den = 1;
		images[n].zoom_num = 1;
		images[n].zoom = 1.0f;
	}
}

static float get_img_zoom(image_id n) {
	if(  n == IMG_EMPTY  ) {
		return 1.0;
	}
	if(  n >= images.size()  ) {
		return 1.0;
	}
	return images[n].zoom;
}


// get next smallest size when scaling to percent
static scr_size simgraphgl_get_best_matching_size(const image_id n, sint16 zoom_percent)
{
	if (n < images.size()  &&  images[n].base_h > 0) {
		int new_w = (images[n].base_w * zoom_percent + 1) / 100;
		for (int i = 0; i <= MAX_ZOOM_FACTOR; i++) {
			int zoom_w = (images[n].base_w * g_simgraphgl.zoom_num[i]) / g_simgraphgl.zoom_den[i];
			int zoom_h = (images[n].base_h * g_simgraphgl.zoom_num[i]) / g_simgraphgl.zoom_den[i];
			if (zoom_w <= new_w) {
				// first size smaller or equal to requested
				return scr_size(zoom_w, zoom_h);
			}
		}
	}
	return scr_size(32, 32); // default size
}



// force a certain size on a image (for rescaling tool images)
static void simgraphgl_fit_img_to_width(const image_id n, sint16 new_w)
{
	float zoom = get_img_zoom( n );
	if(  n < images.size() && images[n].base_h > 0 &&
	                ceil( images[n].base_w * zoom ) != new_w  ) {
		int old_zoom_factor = zoom_factor;
		for(  int i = 0; i <= MAX_ZOOM_FACTOR; i++  ) {
			int zoom_w = ( images[n].base_w * g_simgraphgl.zoom_num[i] ) / g_simgraphgl.zoom_den[i];
			if(  zoom_w <= new_w  ) {
				uint8 old_zoom_flag = images[n].flags & FLAG_ZOOMABLE;
				images[n].flags |= FLAG_ZOOMABLE;
				zoom_factor = i;
				rezoom_img( n );
				images[n].flags &= ~FLAG_ZOOMABLE;
				images[n].flags |= old_zoom_flag;
				zoom_factor = old_zoom_factor;
				return;
			}
		}
	}
}


static void calc_base_pal_from_night_shift(const int night)
{
	const int night2 = min( night, 4 );
	const int day = 4 - night2;
	unsigned int i;
	assert( simgraph_main_thread == pthread_self() );

	// constant multiplier 0,66 - dark night  255 will drop to 49, 55 to 10
	//                     0,7  - dark, but all is visible     61        13
	//                     0,73                                72        15
	//                     0,75 - quite bright                 80        17
	//                     0,8    bright                      104        22

	const double RG_night_multiplier = pow( 0.75, night ) * ( ( light_level + 8.0 ) / 8.0 );
	const double B_night_multiplier  = pow( 0.83, night ) * ( ( light_level + 8.0 ) / 8.0 );

	for(  i = 0; i < 0x8000; i++  ) {
		// (1<<15) this is total no of all possible colors in RGB555)
		// RGB 555 input
		int R = ( i & 0x7C00 ) >> 7;
		int G = ( i & 0x03E0 ) >> 2;
		int B = ( i & 0x001F ) << 3;
		// lines generate all possible colors in 555RGB code - input
		// however the result is in 888RGB - 8bit per channel

		R = (int)( R * RG_night_multiplier );
		G = (int)( G * RG_night_multiplier );
		B = (int)( B * B_night_multiplier );

		rgbmap_day_night[i] = get_system_color( { (uint8)R, (uint8)G, (uint8)B } );
	}

	// again the same but for transparent colors
	for(  i = 0; i < 0x0400; i++  ) {
		// RGB 343 input
		int R = ( i & 0x0380 ) >> 2;
		int G = ( i & 0x0078 ) << 1;
		int B = ( i & 0x0007 ) << 5;

		// lines generate all possible colors in 343RGB code - input
		// however the result is in 888RGB - 8bit per channel
		R = (int)( R * RG_night_multiplier );
		G = (int)( G * RG_night_multiplier );
		B = (int)( B *  B_night_multiplier );

		PIXVAL color = get_system_color( { (uint8)R, (uint8)G, (uint8)B } );
		rgbmap_day_night[0x8000 + MAX_PLAYER_COUNT + LIGHT_COUNT + i] = color;
	}

	// player color map (and used for map display etc.)
	for(  i = 0; i < SPECIAL_COLOR_COUNT; i++  ) {
		const int R = (int)( special_pal[i].r * RG_night_multiplier );
		const int G = (int)( special_pal[i].g * RG_night_multiplier );
		const int B = (int)( special_pal[i].b *  B_night_multiplier );

		specialcolormap_day_night[i] = get_system_color( { (uint8)R, (uint8)G, (uint8)B } );
	}

	// special light colors (actually, only non-darkening greys should be used)
	for(  i = 0; i < LIGHT_COUNT; i++  ) {
		specialcolormap_day_night[SPECIAL_COLOR_COUNT + i] = get_system_color( display_day_lights[i] );
	}

	// init with black for forbidden colors
	for(  i = SPECIAL_COLOR_COUNT + LIGHT_COUNT; i < 256; i++  ) {
		specialcolormap_day_night[i] = 0;
	}

	// default player colors
	for(  i = 0; i < 8; i++  ) {
		rgbmap_day_night[0x8000 + i] = specialcolormap_day_night[player_offsets[0][0] + i];
		rgbmap_day_night[0x8008 + i] = specialcolormap_day_night[player_offsets[0][1] + i];
	}
	player_night = 0;

	// Lights
	for(  i = 0; i < LIGHT_COUNT; i++  ) {
		const int day_R = display_day_lights[i].r;
		const int day_G = display_day_lights[i].g;
		const int day_B = display_day_lights[i].b;

		const int night_R = display_night_lights[i].r;
		const int night_G = display_night_lights[i].g;
		const int night_B = display_night_lights[i].b;

		const int R = ( day_R * day + night_R * night2 ) >> 2;
		const int G = ( day_G * day + night_G * night2 ) >> 2;
		const int B = ( day_B * day + night_B * night2 ) >> 2;

		PIXVAL color = get_system_color( { (uint8)max( R, 0 ), (uint8)max( G, 0 ), (uint8)max( B, 0 ) } );
		rgbmap_day_night[0x8000 + MAX_PLAYER_COUNT + i] = color;
	}
	updateRGBMap( rgbmap_day_night_tex,  rgbmap_day_night,
	              0x4000000000000000ULL |
	              ( ( light_level & 0xffULL ) << 16 ) |
	              ( ( night_shift & 0xffULL ) << 24 ) |
	              player_offsets[0][0] |
	              ( player_offsets[0][1] << 8 )
	            );
}


static void simgraphgl_set_daynight_level(int night)
{
	if(  night != night_shift  ) {
		night_shift = night;
		MUTEX_LOCK( rgbmap_mutex );

		calc_base_pal_from_night_shift( night );

		MUTEX_UNLOCK( rgbmap_mutex );

		simgraphgl_mark_screen_dirty();
	}
}


// set first and second company color for player
static void simgraphgl_set_player_color_scheme(const int player, const uint8 col1, const uint8 col2)
{
	if(  player_offsets[player][0] != col1 || player_offsets[player][1] != col2  ) {
		// set new player colors
		player_offsets[player][0] = col1;
		player_offsets[player][1] = col2;

		if(  player == player_day || player == player_night  ) {
			// and recalculate map (and save it)
			MUTEX_LOCK( rgbmap_mutex );

			calc_base_pal_from_night_shift( 0 );
			memcpy( rgbmap_all_day, rgbmap_day_night, RGBMAPSIZE * sizeof(PIXVAL) );
			if(  night_shift != 0  ) {
				calc_base_pal_from_night_shift( night_shift );
			}
			// calc_base_pal_from_night_shift resets player_night to 0
			player_day = player_night;
			updateRGBMap( rgbmap_all_day_tex, rgbmap_all_day,
			              0x8000000000000000ULL |
			              player_offsets[player][0] |
			              ( player_offsets[player][1] << 8 )
			            );

			MUTEX_UNLOCK( rgbmap_mutex );
		}
		simgraphgl_mark_screen_dirty();
	}
}


static void createIndexImgTex(unsigned int image_idx)
{
	struct imd &image = images[image_idx];
	scr_coord_val w = image.base_w;
	scr_coord_val h = image.base_h;

	if(  h <= 0 || w <= 0  ) {
		image.index_x1 = 0;
		image.index_y1 = 0;
		image.index_tex_w = 1;
		image.index_tex_h = 1;
		image.index_tex = invalidTexname();
		return;
	}
	rgbaatlas.destroyTexture( image_idx * 16 + 2 );

	const PIXVAL *sp = image.base_data;
	std::vector<char> tmp;
	tmp.resize( w * h * sizeof(PIX32) );
	memset( tmp.data(), 0, w * h * sizeof(PIX32) );
	PIX32 *p = (PIX32 *)tmp.data();
	scr_coord_val y;
	for(  y = 0; y < h; y++  ) {
		scr_coord_val xpos = 0;
		uint16 runlen = *sp++;
		do {
			// we start with a clear run
			runlen &= ~TRANSPARENT_RUN;
			xpos += runlen;

			// now get colored pixels
			runlen = *sp++;
			runlen &= ~TRANSPARENT_RUN;

			scr_coord_val x;
			for(  x = 0; x < runlen && x + xpos < w; x++  ) {
				/* directly using the indexed colors.
				 could extract the transparency information
				 here and map the the correct colors or do
				 it in or around updateRGBMap() */
				STORED_PIXVAL col = sp[x];
				p[x + xpos].R = col & 0xff;
				p[x + xpos].G = col >> 8;
				p[x + xpos].B = 0;
				p[x + xpos].A = 0xff;
			}
			sp += runlen;
			xpos += runlen;
		} while(  ( runlen = *sp++ )  );
		p += w;
	}

	unsigned int tex_x, tex_y;
	TextureAtlas_Texname tex = rgbaatlas.createTexture( image_idx * 16 + 2,
	                           w, h, tex_x, tex_y,
	                           image.index_x1, image.index_y1,
	                           image.index_tex_w, image.index_tex_h );

	if(  isValidTexname( tex )  ) {
		rgbaatlas.uploadTextureData( tex, tex_x, tex_y, w, h, w, 4,
		                             GL_RGBA, GL_UNSIGNED_BYTE,
		                             std::move( tmp ) );
	}

	image.index_tex = tex;
}


static void createBaseImgTex(unsigned int image_idx)
{
	struct imd &image = images[image_idx];
	scr_coord_val w = image.base_w;
	scr_coord_val h = image.base_h;
	if(  h <= 0 || w <= 0  ) {
		image.base_x1 = 0;
		image.base_y1 = 0;
		image.base_tex_w = 1;
		image.base_tex_h = 1;
		image.base_tex = invalidTexname();
		return;
	}
	rgbaatlas.destroyTexture( image_idx * 16 + 1 );

	const PIXVAL *sp = image.base_data;
	std::vector<char> tmp;
	tmp.resize( w * h * sizeof(PIX32) );
	memset( tmp.data(), 0, w * h * sizeof(PIX32) );
	PIX32 *p = (PIX32 *)tmp.data();
	scr_coord_val y;
	for(  y = 0; y < h; y++  ) {
		scr_coord_val xpos = 0;
		uint16 runlen = *sp++;
		do {
			// we start with a clear run
			runlen &= ~TRANSPARENT_RUN;
			xpos += runlen;

			// now get colored pixels
			runlen = *sp++;

			runlen &= ~TRANSPARENT_RUN;

			scr_coord_val x;
			for(  x = 0; x < runlen; x++  ) {
				/* RGB565 to ARGB8888. no transparency encoded. */
				STORED_PIXVAL col = sp[x];
				p[x + xpos].R = ( ( ( col & 0xf800 ) * 0x21 ) >> 13 )
				                & 0xff;
				p[x + xpos].G = ( ( ( col & 0x07e0 ) * 0x41 ) >> 9 )
				                & 0xff;
				p[x + xpos].B = ( ( ( col & 0x001f ) * 0x21 ) >> 2 )
				                & 0xff;
				p[x + xpos].A = 0xff;
			}
			sp += runlen;
			xpos += runlen;
		} while(  ( runlen = *sp++ )  );
		p += w;
	}

	unsigned int tex_x, tex_y;
	TextureAtlas_Texname tex = rgbaatlas.createTexture( image_idx * 16 + 1,
	                           w, h, tex_x, tex_y,
	                           image.base_x1, image.base_y1,
	                           image.base_tex_w, image.base_tex_h );

	if(  isValidTexname( tex )  ) {
		rgbaatlas.uploadTextureData( tex, tex_x, tex_y, w, h, w, 4,
		                             GL_RGBA, GL_UNSIGNED_BYTE,
		                             std::move( tmp ) );
	}

	image.base_tex = tex;
}


static image_id simgraphgl_register_image(const image_t *image_in)
{
	assert( simgraph_main_thread == pthread_self() );
	struct imd *image;

	/* valid image? */
	if(  image_in->len == 0 || image_in->h == 0  ) {
		dbg->warning( "register_image()", "Ignoring image %d because of missing data", images.size() );
		return IMG_EMPTY;
	}

	const image_id id = images.size();
	images.resize( id + 1 );
	image = &images.back();

	image->len = image_in->len;

	image->base_x = image_in->x;
	image->base_w = image_in->w;
	image->base_y = image_in->y;
	image->base_h = image_in->h;

	// since we do not recode them, we can work with the original data
	image->base_data = image_in->data;

	image->base_tex = invalidTexname();
	image->index_tex = invalidTexname();

	image->zoom_num = 1;
	image->zoom_den = 1;
	image->zoom = 1.0f;
	image->flags = 0;
	if(  image_in->zoomable  ) {
		image->flags |= FLAG_ZOOMABLE;
	}

	return id;
}


// delete all images above a certain number ...
// (mostly needed when changing climate zones)
static void simgraphgl_free_all_images_above(image_id above)
{
	flushDrawCommands();

	for(  unsigned int i = above; i < images.size(); i++  ) {
		rgbaatlas.destroyTexture( i * 16 + 1 );
		rgbaatlas.destroyTexture( i * 16 + 2 );
	}
	images.resize( above );
}


// query offsets
static scr_rect simgraphgl_get_image_offset(image_id image)
{
	if(  image < images.size()  ) {
		float zoom = get_img_zoom( image );
		return scr_rect{
			(scr_coord_val)floor( images[image].base_x * zoom ),
			(scr_coord_val)floor( images[image].base_y * zoom ),
			(scr_coord_val)ceil( images[image].base_w * zoom ),
			(scr_coord_val)ceil( images[image].base_h * zoom )
		};
	}
	else {
		return scr_rect{ 0, 0, 0, 0 };
	}
}


// query un-zoomed offsets
static scr_rect simgraphgl_get_base_image_offset(image_id image)
{
	if(  image < images.size()  ) {
		return scr_rect{
			images[image].base_x,
			images[image].base_y,
			images[image].base_w,
			images[image].base_h
		};
	}
	else {
		return scr_rect{ 0, 0, 0, 0 };
	}
}

// ------------------ display all kind of images from here on ------------------------------

// forward declaration, implementation is further below
PIXVAL colors_blend_alpha32(PIXVAL background, PIXVAL foreground, int alpha);

static uint64_t tex_hash(const void *ptr, size_t size)
{
	//take max max_samples samples
	const char *p = (const char*)ptr;
	unsigned int smps = size / 8;
	unsigned int off = 8;
	if(  smps > 5000  ) {
		off = ( size + 4999 ) / 5000;
		if(  off & 7  ) {
			off &= ~7;
			off += 8;
		}
		smps = size / off;
	}
	uint64_t h = uint64_t( ptr );
	while(  smps > 0  ) {
		h ^= h >> 3;
		h ^= h << 61;
		h ^= *(const uint64_t*)p;
		p += off;
		smps--;
	}
	return h;
}


//these do change relatively often and keep their data around, so we can
//key our internal data off their data pointer
static TextureAtlas_Texname getArrayTex(const PIXVAL *arr,
                scr_coord_val w, scr_coord_val h,
                GLfloat &tcx, GLfloat &tcy, GLfloat &tcw, GLfloat &tch)
{
	if(  w * h == 0  ) {
		tcx = 0;
		tcy = 0;
		tcw = 1;
		tch = 1;
		return invalidTexname();
	}
	size_t byte_size = w * h * sizeof(PIXVAL);
	TextureAtlas_Texname atlastexname = arrayatlas.getTexture( (void const *)arr );
	auto it = arrayInfo.find( (void const *)arr );
	if(  it == arrayInfo.end()  ) {
		assert( !isValidTexname( atlastexname ) );
		it = arrayInfo.insert( std::make_pair
		                       ( (void const *)arr, ArrayInfo() ) ).first;
		it->second.hash = tex_hash( arr, byte_size );
		it->second.use_ctr = 1;
		it->second.change_ctr = 1;
	}
	else if(  !isValidTexname( atlastexname )  ) {
		TextureAtlas_Texname texname = rgbaatlas.getTexture( (uintptr_t)arr,
		                               tcx, tcy, tcw, tch );
		if(  isValidTexname( texname )  ) {
			//check if it has been changed, but only if it is not
			//changing often(then we avoid the hash function overhead
			//and go straight to reuploading)
			if(  it->second.use_ctr < 100 ||
			                it->second.use_ctr / 3 < it->second.change_ctr  ) {
				uint64_t hash = tex_hash( arr, byte_size );
				if(  hash == it->second.hash  ) {
					it->second.use_ctr++;
					return texname;
				}
				else {
					it->second.hash = hash;
				}
				it->second.change_ctr++;
			}
			else {
				rgbaatlas.destroyTexture( (uintptr_t)arr );

				atlastexname = arrayatlas.createTexture( (void const *)arr );
			}
		}
	}

	if(  !isValidTexname( atlastexname )  ) {
		unsigned int tex_x, tex_y;
		TextureAtlas_Texname texname = rgbaatlas.createTexture(
		                (uintptr_t)arr,
		                w, h, tex_x, tex_y, tcx, tcy, tcw, tch );

		if(  isValidTexname( texname )  ) {

			rgbaatlas.uploadTextureData( texname,
			                             tex_x, tex_y,
			                             w, h, w, 2,
			                             GL_RGB, GL_UNSIGNED_SHORT_5_6_5,
			                             arr, byte_size );
			return texname;
		}
		else {
			rgbaatlas.destroyTexture( (uintptr_t)arr );

			atlastexname = arrayatlas.createTexture( (void const *)arr );
		}
	}

	arrayatlas.uploadTextureData( atlastexname,
	                              w, h,
	                              w, 2, GL_RGBA, GL_RGB, GL_UNSIGNED_SHORT_5_6_5,
	                              arr, byte_size
	                            );

	tcx = 0;
	tcy = 0;
	tcw = 1;
	tch = 1;
	return atlastexname;
}

static TextureAtlas_Texname getGlyphTex(uint32_t c, const font_t *fnt,
                GLfloat &tcx, GLfloat &tcy,
                GLfloat &tcw, GLfloat &tch)
{
	TextureAtlas_Texname tex = charatlas.getTexture( c, tcx, tcy, tcw, tch );
	if(  isValidTexname( tex )  ) {
		return tex;
	}

	const font_t::glyph_t &glyph = fnt->get_glyph( c );
	sint16 glyph_width = glyph.width;
	sint16 glyph_height = glyph.height;
	//we ignore the y_offset.

	unsigned int tex_x = 0, tex_y = 0;
	tex = charatlas.createTexture( c,
	                               glyph_width, glyph_height,
	                               tex_x, tex_y,
	                               tcx, tcy, tcw, tch );

	if(  isValidTexname( tex )  ) {
		//now upload the array
		const uint8 *d = glyph.bitmap;
		std::vector<char> tmp;
		tmp.resize( glyph_width * glyph_height );
		uint8_t *p = ( uint8_t * )tmp.data();
		unsigned int i;
		for(  i = 0;  i < unsigned( glyph_height * glyph_width );  i++  ) {
			int alpha = *d++;
			if(  alpha > 31  ) {
				alpha = 0xff;
			}
			else {
				alpha = ( alpha * 0x21 ) / 4;
			}
			*p++ = alpha;
		}

		charatlas.uploadTextureData( tex,
		                             tex_x, tex_y,
		                             glyph_width, glyph_height, glyph_width, 1,
		                             GL_ALPHA, GL_UNSIGNED_BYTE,
		                             std::move( tmp ) );
	}

	return tex;
}


static void display_img_pc(const image_id n,
                           scr_coord_val xp, scr_coord_val yp, float zoom,
                           sint8 player_nr, bool daynight
                           CLIP_NUM_DEF)
{
	//the compiler takes only the bits it needs from this copy, but
	//avoids extra memory accesses
	const struct imd image = images[n];
	scr_coord_val w = ceil( image.base_w * zoom );
	scr_coord_val h = ceil( image.base_h * zoom );
	scr_coord_val rw = w;
	scr_coord_val rh = h;
	xp += floor( image.base_x * zoom );
	yp += floor( image.base_y * zoom );

	const scr_coord_val xoff = clip_wh( &xp, &w, CR.clip_rect.x, CR.clip_rect.xx );
	const scr_coord_val yoff = clip_wh( &yp, &h, CR.clip_rect.y, CR.clip_rect.yy );

	if(  w > 0 && h > 0  ) {
		if(  !isValidTexname( images[n].index_tex )  ) {
			createIndexImgTex( n );
		}
		//same as above
		const struct imd image = images[n];
		TextureAtlas_Texname tex = image.index_tex;
		GLfloat x1 = image.index_x1;
		GLfloat y1 = image.index_y1;
		GLfloat tex_w = image.index_tex_w;
		GLfloat tex_h = image.index_tex_h;

		GLfloat tex_xscale = tex_w / rw;
		GLfloat tex_yscale = tex_h / rh;

		// colors for 2nd company color
		TextureAtlas_Texname rgbmap_tex =
		activate_player_color( player_nr, daynight CLIP_NUM_PAR );

		DrawCommandKey cmdkey;
		cmdkey.cr = CR;
		cmdkey.tex = tex;
		cmdkey.rgbmap_tex = rgbmap_tex;
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 1;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  x1 + xoff * tex_xscale,
		                  y1 + yoff * tex_yscale,
		                  x1 + ( xoff + w ) * tex_xscale,
		                  y1 + ( yoff + h ) * tex_yscale,
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor( 0, 0, 0, 0 )
		                  CLIP_NUM_PAR
		                );
	}
}


// only used for GUI
static void simgraphgl_draw_img_aligned(const image_id n, scr_rect area, int align, const bool dirty)
{
	if(  n < images.size()  ) {
		scr_coord_val x, y;

		float zoom = get_img_zoom( n );
		// either the image is not touced or moved to middle or right of the rect
		x = area.x;
		if(  ( align & ALIGN_RIGHT ) == ALIGN_CENTER_H  ) {
			x -= floor( images[n].base_x * zoom );
			x += ( area.w - ceil( images[n].base_w * zoom ) ) / 2;
		}
		else if(  ( align & ALIGN_RIGHT ) == ALIGN_RIGHT  ) {
			x = area.get_right() - ceil( ( images[n].base_x + images[n].base_w ) * zoom );
		}

		// either the image is not touced or moved to middle or bottom of the rect
		y = area.y;
		if(  ( align & ALIGN_BOTTOM ) == ALIGN_CENTER_V  ) {
			y -= floor( images[n].base_y * zoom );
			y += ( area.h - ceil( images[n].base_h * zoom ) ) / 2;
		}
		else if(  ( align & ALIGN_BOTTOM ) == ALIGN_BOTTOM  ) {
			y = area.get_bottom() - ceil( ( images[n].base_y + images[n].base_h ) * zoom );
		}

		gfx->draw_color_img( n, x, y, 0, false, dirty  CLIP_NUM_DEFAULT );
	}
}


/**
 * Draw image with vertical clipping (quickly) and horizontal (slowly)
 */
static void simgraphgl_draw_img_aux(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr_raw, const bool /*daynight*/, const bool /*dirty*/  CLIP_NUM_DEF)
{
	if(  n < images.size()  ) {
		// only use player images if needed
		const sint8 use_player = player_nr_raw;
		// need to go to nightmode and or re-zoomed?

		rezoom_img( n );

		// now, since zooming may have change this image
		float zoom = get_img_zoom( n );
		display_img_pc( n,
		                xp, yp, zoom,
		                use_player, true
		                CLIP_NUM_PAR );
	}
}


// local helper function for tiles buttons
static void display_three_image_row(image_id i1, image_id i2, image_id i3, scr_rect row, FLAGGED_PIXVAL)
{
	if(  i1 != IMG_EMPTY  ) {
		float zoom1 = get_img_zoom( i1 );
		scr_coord_val w = ceil( images[i1].base_w * zoom1 );
		gfx->draw_color_img( i1, row.x, row.y, 0, false, true  CLIP_NUM_DEFAULT );
		row.x += w;
		row.w -= w;
	}
	// right
	if(  i3 != IMG_EMPTY  ) {
		float zoom3 = get_img_zoom( i3 );
		scr_coord_val w = ceil( images[i3].base_w * zoom3 );
		gfx->draw_color_img( i3, row.get_right() - w, row.y, 0, false, true  CLIP_NUM_DEFAULT );
		row.w -= w;
	}
	// middle
	if(  i2 != IMG_EMPTY  ) {
		float zoom2 = get_img_zoom( i2 );
		scr_coord_val w = ceil( images[i2].base_w * zoom2 );
		// tile it wide
		while(  w <= row.w  ) {
			gfx->draw_color_img( i2, row.x, row.y, 0, false, true  CLIP_NUM_DEFAULT );
			row.x += w;
			row.w -= w;
		}
		// for the rest we have to clip the rectangle
		if(  row.w > 0  ) {
			clip_dimension const cl = simgraphgl_get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
			simgraphgl_set_clip_rect( cl.x, cl.y, max( 0, min( row.get_right(), cl.xx ) - cl.x ), cl.h  CLIP_NUM_DEFAULT, false );
			gfx->draw_color_img( i2, row.x, row.y, 0, false, true  CLIP_NUM_DEFAULT );
			simgraphgl_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}

static scr_coord_val get_img_width(image_id img)
{
	if(  img == IMG_EMPTY  ) {
		return 0;
	}
	float zoom = get_img_zoom( img );
	return ceil( images[img].base_w * zoom );
}
static scr_coord_val get_img_height(image_id img)
{
	if(  img == IMG_EMPTY  ) {
		return 0;
	}
	float zoom = get_img_zoom( img );
	return ceil( images[img].base_h * zoom );
}

typedef void (*DISP_THREE_ROW_FUNC)(image_id, image_id, image_id, scr_rect, FLAGGED_PIXVAL);

/**
 * Base method to display a 3x3 array of images to fit the scr_rect.
 * Special cases:
 * - if images[*][1] are empty, display images[*][0] vertically aligned
 * - if images[1][*] are empty, display images[0][*] horizontally aligned
 */
static void display_img_stretch_intern(const stretch_map_t &imag, scr_rect area, DISP_THREE_ROW_FUNC display_three_image_rowf, FLAGGED_PIXVAL color)
{
	scr_coord_val h_top    = max( max( get_img_height( imag[0][0] ), get_img_height( imag[1][0] ) ), get_img_height( imag[2][0] ) );
	scr_coord_val h_middle = max( max( get_img_height( imag[0][1] ), get_img_height( imag[1][1] ) ), get_img_height( imag[2][1] ) );
	scr_coord_val h_bottom = max( max( get_img_height( imag[0][2] ), get_img_height( imag[1][2] ) ), get_img_height( imag[2][2] ) );

	// center vertically if images[*][1] are empty, display images[*][0]
	if(  imag[0][1] == IMG_EMPTY && imag[1][1] == IMG_EMPTY && imag[2][1] == IMG_EMPTY  ) {
		scr_coord_val h = max( h_top, get_img_height( imag[1][1] ) );
		// center vertically
		area.y += ( area.h - h ) / 2;
	}

	// center horizontally if images[1][*] are empty, display images[0][*]
	if(  imag[1][0] == IMG_EMPTY && imag[1][1] == IMG_EMPTY && imag[1][2] == IMG_EMPTY  ) {
		scr_coord_val w_left = max( max( get_img_width( imag[0][0] ), get_img_width( imag[0][1] ) ), get_img_width( imag[0][2] ) );
		// center vertically
		area.x += ( area.w - w_left ) / 2;
	}

	// top row
	display_three_image_rowf( imag[0][0], imag[1][0], imag[2][0], area, color );

	// bottom row
	if(  h_bottom > 0  ) {
		scr_rect row( area.x, area.y + area.h - h_bottom, area.w, h_bottom );
		display_three_image_rowf( imag[0][2], imag[1][2], imag[2][2], row, color );
	}

	// now stretch the middle
	if(  h_middle > 0  ) {
		scr_rect row( area.x, area.y + h_top, area.w, area.h - h_top - h_bottom );
		// tile it wide
		while(  h_middle <= row.h  ) {
			display_three_image_rowf( imag[0][1], imag[1][1], imag[2][1], row, color );
			row.y += h_middle;
			row.h -= h_middle;
		}
		// for the rest we have to clip the rectangle
		if(  row.h > 0  ) {
			clip_dimension const cl = simgraphgl_get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
			simgraphgl_set_clip_rect( cl.x, cl.y, cl.w, max( 0, min( row.get_bottom(), cl.yy ) - cl.y )  CLIP_NUM_DEFAULT, false );
			display_three_image_rowf( imag[0][1], imag[1][1], imag[2][1], row, color );
			simgraphgl_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}


static void simgraphgl_draw_stretch_map(const stretch_map_t &imag, scr_rect area)
{
	display_img_stretch_intern( imag, area, display_three_image_row, 0 );
}

static void display_three_blend_row(image_id i1, image_id i2, image_id i3, scr_rect row, FLAGGED_PIXVAL color)
{
	if(  i1 != IMG_EMPTY  ) {
		float zoom1 = get_img_zoom( i1 );
		scr_coord_val w = ceil( images[i1].base_w * zoom1 );
		gfx->draw_rezoomed_img_blend( i1, row.x, row.y, 0, color, false, true  CLIPNUM_IGNORE );
		row.x += w;
		row.w -= w;
	}
	// right
	if(  i3 != IMG_EMPTY  ) {
		float zoom3 = get_img_zoom( i3 );
		scr_coord_val w = ceil( images[i3].base_w * zoom3 );
		gfx->draw_rezoomed_img_blend( i3, row.get_right() - w, row.y, 0, color, false, true  CLIPNUM_IGNORE );
		row.w -= w;
	}
	// middle
	if(  i2 != IMG_EMPTY  ) {
		float zoom2 = get_img_zoom( i2 );
		scr_coord_val w = ceil( images[i2].base_w * zoom2 );
		// tile it wide
		while(  w <= row.w  ) {
			gfx->draw_rezoomed_img_blend( i2, row.x, row.y, 0, color, false, true CLIPNUM_IGNORE );
			row.x += w;
			row.w -= w;
		}
		// for the rest we have to clip the rectangle
		if(  row.w > 0  ) {
			clip_dimension const cl = simgraphgl_get_clip_rect( CLIP_NUM_DEFAULT_VALUE );
			simgraphgl_set_clip_rect( cl.x, cl.y, max( 0, min( row.get_right(), cl.xx ) - cl.x ), cl.h  CLIP_NUM_DEFAULT, false );
			gfx->draw_rezoomed_img_blend( i2, row.x, row.y, 0, color, false, true  CLIPNUM_IGNORE );
			simgraphgl_set_clip_rect( cl.x, cl.y, cl.w, cl.h  CLIP_NUM_DEFAULT, false );
		}
	}
}


// this displays a 3x3 array of images to fit the scr_rect like above, but blend the color
static void simgraphgl_draw_stretch_map_blend(const stretch_map_t &imag, scr_rect area, FLAGGED_PIXVAL color)
{
	display_img_stretch_intern( imag, area, display_three_blend_row, color );
}


/**
 * Draw Image, replaced player color
 */
void simgraphgl_draw_color_img(const image_id n, scr_coord_val xp, scr_coord_val yp, sint8 player_nr_raw, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	if(  n < images.size()  ) {
		// do we have to use a player nr?
		const sint8 player_nr = player_nr_raw;

		// first: size check
		rezoom_img( n );

		if(  daynight || night_shift == 0  ) {
			simgraphgl_draw_img_aux( n, xp, yp, player_nr, true, dirty  CLIP_NUM_PAR );
			return;
		}
		else {
			// do player colour substitution but not daynight - can't use cached images. Do NOT call multithreaded.
			// now test if visible and clipping needed
			// color replacement needs the original data => sp points to non-cached data
			display_img_pc( n,
			                xp, yp, 1.0f,
			                player_nr >= 0 ? player_nr : 0, daynight
			                CLIP_NUM_PAR );
		}
	} // number ok
}


/**
 * draw unscaled images, replaces base color
 */
static void simgraphgl_draw_base_img(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	if(  g_simgraphgl.tile_raster_width == g_simgraphgl.base_tile_raster_width  ) {
		// same size => use standard routine
		simgraphgl_draw_color_img( n, xp, yp, player_nr, daynight, dirty  CLIP_NUM_PAR );
	}
	else if(  n < images.size()  ) {
		// color replacement needs the original data => sp points to non-cached data
		display_img_pc( n,
		                xp, yp, 1.0f,
		                player_nr >= 0 ? player_nr : 0, daynight
		                CLIP_NUM_PAR );
	} // number ok
}

inline PIXVAL colors_blend25(PIXVAL background, PIXVAL foreground) { return rgb_shr1( background ) + rgb_shr2( background ) + rgb_shr2( foreground ); }
inline PIXVAL colors_blend50(PIXVAL background, PIXVAL foreground) { return rgb_shr1( background ) + rgb_shr1( foreground ); }
inline PIXVAL colors_blend75(PIXVAL background, PIXVAL foreground) { return rgb_shr2( background ) + rgb_shr1( foreground ) + rgb_shr2( foreground ); }
inline PIXVAL colors_blend_alpha32(PIXVAL background, PIXVAL foreground, int alpha)
{
	uint32 b = ( ( background << 16 ) | background ) & MASK_32;
	uint32 f = ( ( foreground << 16 ) | foreground ) & MASK_32;
	uint32 r = ( ( f * alpha + ( 32 - alpha ) * b ) >> 5 ) & MASK_32;
	return r | ( r >> 16 );
}

// Blends two colors. Possible values for alpha: 0..32
PIXVAL display_blend_colors_alpha32(PIXVAL background, PIXVAL foreground, int alpha)
{
	// alpha takes values 0 .. 32
	switch( alpha ) {
		case 0: // nothing to do ...
			return background;
		case 8:
			return colors_blend25( background, foreground );
		case 16:
			return colors_blend50( background, foreground );
		case 24:
			return colors_blend75( background, foreground );
		case 32:
			return foreground;
		default:
			return colors_blend_alpha32( background, foreground, alpha );
	}
}


// Blends two colors
static PIXVAL simgraphgl_blend_colors(PIXVAL background, PIXVAL foreground, int percent_blend)
{
	return display_blend_colors_alpha32( background, foreground, ( percent_blend * 32 ) / 100 );
}

/**
 * Blends a rectangular region with a color
 */
static void simgraphgl_tint_rect(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL colval, int percent_blend)
{
	scr_coord_val rw = w;
	scr_coord_val rh = h;
	const scr_coord_val xoff = clip_wh( &xp, &w, CR0.clip_rect.x, CR0.clip_rect.xx );
	const scr_coord_val yoff = clip_wh( &yp, &h, CR0.clip_rect.y, CR0.clip_rect.yy );

	if(  w > 0 && h > 0  ) {

		const float alpha = percent_blend / 100.0;

		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = invalidTexname();
		cmdkey.rgbmap_tex = invalidTexname();
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 0;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  xoff / float( rw ),
		                  yoff / float( rh ),
		                  ( xoff + w ) / float( rw ),
		                  ( yoff + h ) / float( rh ),
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, alpha ),
		                  makeColor( ( colval & 0xf800 ) / float( 0xf800 ),
		                             ( colval & 0x07e0 ) / float( 0x07e0 ),
		                             ( colval & 0x001f ) / float( 0x001f ),
		                             1.0 )
		                  CLIP_NUM_DEFAULT
		                );
	}
}


static void display_img_blend_wc(const image_id n,
                                 scr_coord_val xp, scr_coord_val yp,
                                 scr_coord_val w, scr_coord_val h,
                                 TextureAtlas_Texname rgbmap_tex,
                                 float alpha  CLIP_NUM_DEF)
{
	TextureAtlas_Texname tex = images[n].index_tex;
	GLfloat x1 = images[n].index_x1;
	GLfloat y1 = images[n].index_y1;
	GLfloat tex_w = images[n].index_tex_w;
	GLfloat tex_h = images[n].index_tex_h;

	GLfloat tex_xscale = tex_w / w;
	GLfloat tex_yscale = tex_h / h;

	const scr_coord_val xoff = clip_wh( &xp, &w, CR.clip_rect.x, CR.clip_rect.xx );
	const scr_coord_val yoff = clip_wh( &yp, &h, CR.clip_rect.y, CR.clip_rect.yy );

	if(  w > 0 && h > 0  ) {
		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = tex;
		cmdkey.rgbmap_tex = rgbmap_tex;
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 1;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  x1 + xoff * tex_xscale,
		                  y1 + yoff * tex_yscale,
		                  x1 + ( xoff + w ) * tex_xscale,
		                  y1 + ( yoff + h ) * tex_yscale,
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, alpha ),
		                  makeColor( 0, 0, 0, 0 )
		                  CLIP_NUM_PAR
		                );
	}
}

static void display_img_blend_wc_colour(const image_id n,
                                        scr_coord_val xp, scr_coord_val yp,
                                        scr_coord_val w, scr_coord_val h,
                                        PIXVAL colour, float alpha  CLIP_NUM_DEF)
{
	TextureAtlas_Texname tex = images[n].index_tex;
	GLfloat x1 = images[n].index_x1;
	GLfloat y1 = images[n].index_y1;
	GLfloat tex_w = images[n].index_tex_w;
	GLfloat tex_h = images[n].index_tex_h;

	GLfloat tex_xscale = tex_w / w;
	GLfloat tex_yscale = tex_h / h;

	const scr_coord_val xoff = clip_wh( &xp, &w, CR.clip_rect.x, CR.clip_rect.xx );
	const scr_coord_val yoff = clip_wh( &yp, &h, CR.clip_rect.y, CR.clip_rect.yy );

	if(  w > 0 && h > 0  ) {
		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = tex;
		cmdkey.rgbmap_tex = invalidTexname();
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 0;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  x1 + xoff * tex_xscale,
		                  y1 + yoff * tex_yscale,
		                  x1 + ( xoff + w ) * tex_xscale,
		                  y1 + ( yoff + h ) * tex_yscale,
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, alpha ),
		                  makeColor( ( colour & 0xf800 ) / float( 0xf800 ),
		                             ( colour & 0x07e0 ) / float( 0x07e0 ),
		                             ( colour & 0x001f ) / float( 0x001f ),
		                             1.0 )
		                  CLIP_NUM_PAR
		                );
	}
}

/* from here code for transparent images */

static void display_img_alpha_wc(const image_id n, const image_id alpha_n,
                                 scr_coord_val xp, scr_coord_val yp,
                                 scr_coord_val w, scr_coord_val h,
                                 TextureAtlas_Texname rgbmap_tex,
                                 const uint8 alpha_flags,
                                 PIXVAL  CLIP_NUM_DEF)
{
	//more exact: r/g/b channel from alphatex is selected by alpha_flags
	//to be the alpha channel for this blt.

	TextureAtlas_Texname tex = images[n].index_tex;
	GLfloat tx1 = images[n].index_x1;
	GLfloat ty1 = images[n].index_y1;
	GLfloat tw = images[n].index_tex_w;
	GLfloat th = images[n].index_tex_h;

	GLfloat txscale = tw / w;
	GLfloat tyscale = th / h;

	TextureAtlas_Texname alphatex = images[alpha_n].base_tex;
	GLfloat ax1 = images[alpha_n].base_x1;
	GLfloat ay1 = images[alpha_n].base_y1;
	GLfloat aw = images[alpha_n].base_tex_w;
	GLfloat ah = images[alpha_n].base_tex_h;

	GLfloat axscale = aw / w;
	GLfloat ayscale = ah / h;

	const scr_coord_val xoff = clip_wh( &xp, &w, CR.clip_rect.x, CR.clip_rect.xx );
	const scr_coord_val yoff = clip_wh( &yp, &h, CR.clip_rect.y, CR.clip_rect.yy );

	if(  w > 0 && h > 0  ) {
		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = tex;
		cmdkey.rgbmap_tex = rgbmap_tex;
		cmdkey.alphatex = alphatex;
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 1;
		cmdkey.uses_alphatex = 1;
		//todo: someone please explain to me why there is 2.0 in alpha is needed here
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  tx1 + xoff * txscale,
		                  ty1 + yoff * tyscale,
		                  tx1 + ( xoff + w ) * txscale,
		                  ty1 + ( yoff + h ) * tyscale,
		                  ax1 + xoff * axscale,
		                  ay1 + yoff * ayscale,
		                  ax1 + ( xoff + w ) * axscale,
		                  ay1 + ( yoff + h ) * ayscale,
		                  makeColor( ( alpha_flags & ALPHA_RED ) ? 2.0 : 0.0,
		                             ( alpha_flags & ALPHA_GREEN ) ? 2.0 : 0.0,
		                             ( alpha_flags & ALPHA_BLUE ) ? 1.0 : 0.0,
		                             0 ),
		                  makeColor( 0, 0, 0, 0 )
		                  CLIP_NUM_PAR
		                );
	}
}


/**
 * draws the transparent outline of an image
 */
static void simgraphgl_draw_rezoomed_img_blend(const image_id n, scr_coord_val xp, scr_coord_val yp, const signed char /*player_nr*/, const FLAGGED_PIXVAL color_index, const bool /*daynight*/, const bool /*dirty*/  CLIP_NUM_DEF)
{
	if(  n < images.size()  ) {
		// need to go to nightmode and or rezoomed?
		rezoom_img( n );

		// now, since zooming may have change this image
		float zoom = get_img_zoom( n );

		xp += floor( images[n].base_x * zoom );
		yp += floor( images[n].base_y * zoom );

		// get the real color
		const PIXVAL color = color_index & 0xFFFF;
		float alpha = ( color_index & TRANSPARENT_FLAGS ) / TRANSPARENT25_FLAG / 4.0;

		if(  !isValidTexname( images[n].index_tex )  ) {
			createIndexImgTex( n );
		}
		if(  color_index&OUTLINE_FLAG  ) {
			display_img_blend_wc_colour( n,
			                             xp, yp,
			                             ceil( images[n].base_w * zoom ),
			                             ceil( images[n].base_h * zoom ),
			                             color, alpha
			                             CLIP_NUM_PAR );
		}
		else {
			MUTEX_LOCK( rgbmap_mutex );

			TextureAtlas_Texname rgbmap_tex = rgbmap_day_night_tex;

			MUTEX_UNLOCK( rgbmap_mutex );

			display_img_blend_wc( n,
			                      xp, yp,
			                      ceil( images[n].base_w * zoom ),
			                      ceil( images[n].base_h * zoom ),
			                      rgbmap_tex, alpha
			                      CLIP_NUM_PAR );
		}
	}
}


static void simgraphgl_draw_rezoomed_img_alpha(const image_id n, const image_id alpha_n, const unsigned alpha_flags, scr_coord_val xp, scr_coord_val yp, const sint8 /*player_nr*/, const FLAGGED_PIXVAL color_index, const bool /*daynight*/, const bool /*dirty*/  CLIP_NUM_DEF)
{
	if(  n < images.size() && alpha_n < images.size()  ) {
		// need to go to nightmode and or rezoomed?
		rezoom_img( n );
		rezoom_img( alpha_n );
		// alphamap image uses base data as we don't want to recode

		// now, since zooming may have change this image
		float zoom = get_img_zoom( n );

		xp += floor( images[n].base_x * zoom );
		yp += floor( images[n].base_y * zoom );

		// get the real color
		const PIXVAL color = color_index & 0xFFFF;

		if(  !isValidTexname( images[n].index_tex )  ) {
			createIndexImgTex( n );
		}
		if(  !isValidTexname( images[alpha_n].base_tex )  ) {
			createBaseImgTex( alpha_n );
		}

		MUTEX_LOCK( rgbmap_mutex );

		TextureAtlas_Texname rgbmap_tex = rgbmap_day_night_tex;

		MUTEX_UNLOCK( rgbmap_mutex );

		display_img_alpha_wc( n, alpha_n,
		                      xp, yp,
		                      ceil( images[n].base_w * zoom ),
		                      ceil( images[n].base_h * zoom ),
		                      rgbmap_tex,
		                      alpha_flags, color
		                      CLIP_NUM_PAR );
	}
}


// For blending or outlining unzoomed image. Adapted from display_base_img() and display_unzoomed_img_blend()
static void simgraphgl_draw_base_img_blend(const image_id n, scr_coord_val xp, scr_coord_val yp, const signed char player_nr, const FLAGGED_PIXVAL color_index, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	if(  g_simgraphgl.tile_raster_width == g_simgraphgl.base_tile_raster_width  ) {
		// same size => use standard routine
		simgraphgl_draw_rezoomed_img_blend( n, xp, yp, player_nr, color_index, daynight, dirty  CLIP_NUM_PAR );
	}
	else if(  n < images.size()  ) {
		// now test if visible and clipping needed
		scr_coord_val x = images[n].base_x + xp;
		scr_coord_val y = images[n].base_y + yp;
		scr_coord_val w = images[n].base_w;
		scr_coord_val h = images[n].base_h;
		if(  h == 0 || x >= CR.clip_rect.xx || y >= CR.clip_rect.yy || x + w <= CR.clip_rect.x || y + h <= CR.clip_rect.y  ) {
			// not visible => we are done
			// happens quite often ...
			return;
		}

		// new block for new variables
		{
			const PIXVAL color = get_flagged_colour( color_index );
			const uint8 level = get_transparency_level( color_index );

			float alpha = level / 4.0;

			if(  !isValidTexname( images[n].index_tex )  ) {
				createIndexImgTex( n );
			}
			// recode is needed only for blending
			if(  !has_outline_flag( color_index )  ) {
				// colors for 2nd company color
				TextureAtlas_Texname rgbmap_tex;
				if(  player_nr >= 0  ) {
					rgbmap_tex = activate_player_color( player_nr, daynight CLIP_NUM_PAR );
				}
				else {
					// no player
					rgbmap_tex = activate_player_color( 0, daynight CLIP_NUM_PAR );
				}
				display_img_blend_wc( n,
				                      x, y,
				                      images[n].base_w,
				                      images[n].base_h,
				                      rgbmap_tex, alpha
				                      CLIP_NUM_PAR );
			}
			else {
				display_img_blend_wc_colour( n,
				                             x, y,
				                             images[n].base_w,
				                             images[n].base_h,
				                             color, alpha
				                             CLIP_NUM_PAR );
			}
		}
	} // number ok
}


static void simgraphgl_draw_base_img_alpha(const image_id n, const image_id alpha_n, const unsigned alpha_flags, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const FLAGGED_PIXVAL color_index, const bool daynight, const bool dirty  CLIP_NUM_DEF)
{
	if(  g_simgraphgl.tile_raster_width == g_simgraphgl.base_tile_raster_width  ) {
		// same size => use standard routine
		simgraphgl_draw_rezoomed_img_alpha( n, alpha_n, alpha_flags, xp, yp, player_nr, color_index, daynight, dirty  CLIP_NUM_PAR );
	}
	else if(  n < images.size()  ) {
		// now test if visible and clipping needed
		scr_coord_val x = images[n].base_x + xp;
		scr_coord_val y = images[n].base_y + yp;
		scr_coord_val w = images[n].base_w;
		scr_coord_val h = images[n].base_h;
		if(  h == 0 || x >= CR.clip_rect.xx || y >= CR.clip_rect.yy || x + w <= CR.clip_rect.x || y + h <= CR.clip_rect.y  ) {
			// not visible => we are done
			// happens quite often ...
			return;
		}

		// new block for new variables
		{
			const PIXVAL color = get_flagged_colour( color_index );

			// colors for 2nd company color
			TextureAtlas_Texname rgbmap_tex;
			if(  player_nr >= 0  ) {
				rgbmap_tex = activate_player_color( player_nr, daynight CLIP_NUM_PAR );
			}
			else {
				// no player
				rgbmap_tex = activate_player_color( 0, daynight CLIP_NUM_PAR );
			}
			if(  !isValidTexname( images[n].index_tex )  ) {
				createIndexImgTex( n );
			}
			if(  !isValidTexname( images[alpha_n].base_tex )  ) {
				createBaseImgTex( alpha_n );
			}

			display_img_alpha_wc( n, alpha_n,
			                      x, y,
			                      images[n].base_w, images[n].base_h,
			                      rgbmap_tex,
			                      alpha_flags, color
			                      CLIP_NUM_PAR );
		}
	} // number ok
}


// ----------------- basic painting procedures ----------------


// scrolls horizontally, will ignore clipping etc.
static void simgraphgl_move_scroll_band(scr_coord_val start_y, scr_coord_val x_offset, scr_coord_val h)
{
	scrollDrawCommands( start_y, x_offset, h );
	glDisable( GL_TEXTURE_2D );
	glDisable( GL_BLEND );

	if(  x_offset > 0  ) {
		glRasterPos2f( -1,
		               1.f - 2.0f / disp_height * ( start_y + h ) );
		glCopyPixels( x_offset, disp_height - start_y - h,
		              disp_width - x_offset, h, GL_COLOR );
	}
	else {
		glRasterPos2f( -1 + 2.0 / disp_width * x_offset,
		               1.f - 2.0f / disp_height * ( start_y + h ) );
		glCopyPixels( 0,        disp_height - start_y - h,
		              disp_width + x_offset, h, GL_COLOR );
	}
}

/**
 * Draw filled rectangle
 */
static void display_fb_internal(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL colval, scr_coord_val cL, scr_coord_val cR, scr_coord_val cT, scr_coord_val cB )
{
	if(  clip_lr( &xp, &w, cL, cR ) && clip_lr( &yp, &h, cT, cB )  ) {
		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = invalidTexname();
		cmdkey.rgbmap_tex = invalidTexname();
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 0;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  0, 0, 0, 0,
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor( ( colval & 0xf800 ) / float( 0xf800 ),
		                             ( colval & 0x07e0 ) / float( 0x07e0 ),
		                             ( colval & 0x001f ) / float( 0x001f ),
		                             1 )
		                  CLIP_NUM_DEFAULT
		                );
	}
}


static void simgraphgl_draw_rect(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool /*dirty*/)
{
	display_fb_internal( xp, yp, w, h, color, 0, disp_width, 0, disp_height );
}


static void simgraphgl_draw_rect_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool /*dirty*/  CLIP_NUM_DEF)
{
	display_fb_internal( xp, yp, w, h, color, CR.clip_rect.x, CR.clip_rect.xx, CR.clip_rect.y, CR.clip_rect.yy );
}


static void simgraphgl_draw_rect_colors_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL *colors, scr_coord_val num_colors, bool horizontal, bool /*dirty*/  CLIP_NUM_DEF)
{
	if (horizontal) {
		scr_coord_val last_w = 0;
		for (scr_coord_val i = 0; i < num_colors; i++) {
			scr_coord_val next_w = (w * (1 + i)) / num_colors;
			display_fb_internal(xp+last_w, yp, next_w-last_w, h, colors[i], CR.clip_rect.x, CR.clip_rect.xx, CR.clip_rect.y, CR.clip_rect.yy);
			last_w = next_w;
		}
	}
	else {
		scr_coord_val last_h = 0;
		for (scr_coord_val i = 0; i < num_colors; i++) {
			scr_coord_val next_h = (h * (1 + i)) / num_colors;
			display_fb_internal(xp, yp+last_h, w, next_h-last_h, colors[i], CR.clip_rect.x, CR.clip_rect.xx, CR.clip_rect.y, CR.clip_rect.yy);
			last_h = next_h;
		}
	}
}


static void simgraphgl_draw_rounded_rect_clipped(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty)
{
	simgraphgl_draw_rect_clipped(xp+2,   yp,   w-4, h,   color, dirty CLIP_NUM_DEFAULT);
	simgraphgl_draw_rect_clipped(xp,     yp+2, 1,   h-4, color, dirty CLIP_NUM_DEFAULT);
	simgraphgl_draw_rect_clipped(xp+1,   yp+1, 1,   h-2, color, dirty CLIP_NUM_DEFAULT);
	simgraphgl_draw_rect_clipped(xp+w-1, yp+2, 1,   h-4, color, dirty CLIP_NUM_DEFAULT);
	simgraphgl_draw_rect_clipped(xp+w-2, yp+1, 1,   h-2, color, dirty CLIP_NUM_DEFAULT);
}


/**
 * Draw vertical line
 */
static void display_vl_internal(const scr_coord_val xp, scr_coord_val yp, scr_coord_val h, const PIXVAL colval, scr_coord_val cL, scr_coord_val cR, scr_coord_val cT, scr_coord_val cB)
{
	if(  xp >= cL && xp < cR && clip_lr( &yp, &h, cT, cB )  ) {
		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = invalidTexname();
		cmdkey.rgbmap_tex = invalidTexname();
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 0;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + 1,
		                  yp + h,
		                  0, 0, 0, 0,
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor( ( colval & 0xf800 ) / float( 0xf800 ),
		                             ( colval & 0x07e0 ) / float( 0x07e0 ),
		                             ( colval & 0x001f ) / float( 0x001f ),
		                             1 )
		                  CLIP_NUM_DEFAULT
		                );
	}
}


void simgraphgl_draw_vline(const scr_coord_val xp, scr_coord_val yp, scr_coord_val h, const PIXVAL color, bool /*dirty*/)
{
	display_vl_internal( xp, yp, h, color, 0, disp_width, 0, disp_height );
}


static void simgraphgl_draw_vline_clipped(const scr_coord_val xp, scr_coord_val yp, scr_coord_val h, const PIXVAL color, bool /*dirty*/  CLIP_NUM_DEF)
{
	display_vl_internal( xp, yp, h, color, CR.clip_rect.x, CR.clip_rect.xx, CR.clip_rect.y, CR.clip_rect.yy );
}


/**
 * Draw raw Pixel data
 */
static void simgraphgl_draw_array(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, const PIXVAL *arr)
{
	const int arr_w = w;
	const int arr_h = h;

	const scr_coord_val xoff = clip_wh( &xp, &w, CR0.clip_rect.x, CR0.clip_rect.xx );
	const scr_coord_val yoff = clip_wh( &yp, &h, CR0.clip_rect.y, CR0.clip_rect.yy );

	if(  w > 0 && h > 0  ) {
		GLfloat tcx = 0, tcy = 0, tcw = 1, tch = 1;
		TextureAtlas_Texname texname = getArrayTex( arr, arr_w, arr_h,
		                               tcx, tcy, tcw, tch );
		DrawCommandKey cmdkey;
		cmdkey.cr.poly_active = 0;
		cmdkey.tex = texname;
		cmdkey.rgbmap_tex = invalidTexname();
		cmdkey.alphatex = invalidTexname();
		cmdkey.uses_tex = 1;
		cmdkey.uses_rgbmap_tex = 0;
		cmdkey.uses_alphatex = 0;
		queueDrawCommand( cmdkey,
		                  xp,
		                  yp,
		                  xp + w,
		                  yp + h,
		                  tcx + xoff / float( arr_w ) * tcw,
		                  tcy + yoff / float( arr_h ) * tch,
		                  tcx + ( xoff + w ) / float( arr_w ) * tcw,
		                  tcy + ( yoff + h ) / float( arr_h ) * tch,
		                  0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor( 0, 0, 0, 0.5 )
		                  CLIP_NUM_DEFAULT
		                );
	}
}


// --------------------------------- text rendering stuff ------------------------------

static bool simgraphgl_load_font(const char *fname, bool reload)
{
	font_t loaded_fnt;

	if(  fname == NULL  ) {
		dbg->error( "display_load_font", "NULL filename" );
		return false;
	}

	// skip reloading if already in memory, if bdf font
	if(  !reload && default_font.is_loaded() && strcmp( default_font.get_fname(), fname ) == 0  ) {
		return true;
	}

	if(  loaded_fnt.load_from_file( fname )  ) {
		default_font = loaded_fnt;
		default_font_ascent    = default_font.get_ascent();
		default_font_linespace = default_font.get_linespace();

		// find default number width
		const char* digits = "0123456789";
		default_font_numberwidth = 0;
		while (*digits) {
			int pixel = default_font.get_glyph_advance(*digits++);
			if (pixel > default_font_numberwidth) {
				default_font_numberwidth = pixel;
			}
		}

		env_t::fontname = fname;

		flushDrawCommands();
		charatlas.clear();
		return default_font.is_loaded();
	}

	return false;
}


static scr_coord_val simgraphgl_get_char_width(utf32 c)
{
	return default_font.get_glyph_advance( c );
}


static scr_coord_val simgraphgl_get_number_width()
{
	return default_font_numberwidth;
}

/**
 * For the next logical character in the text, returns the character code
 * as well as retrieves the char byte count and the screen pixel width
 * CAUTION : The text pointer advances to point to the next logical character
 */
static utf32 simgraphgl_get_next_char_with_metrics(const char *&text, unsigned char &byte_length, unsigned char &pixel_width)
{
	size_t len = 0;
	utf32 const char_code = utf8_decoder_t::decode( (utf8 const *)text, len );

	if(  char_code==UNICODE_NUL  ) {
		// case : end of text reached -> do not advance text pointer
		// also stop at linebreaks
		byte_length = 0;
		pixel_width = 0;
		return 0;
	}
	else {
		text += len;
		byte_length = (uint8)len;
		pixel_width = (  char_code == '\n'  ) ? default_font.get_glyph_advance( 32 ) : default_font.get_glyph_advance( char_code );
	}
	return char_code;
}


/* returns true, if this is a valid character */
static bool simgraphgl_font_has_character(utf16 char_code)
{
	return default_font.is_valid_glyph( char_code );
}



/*
 * returns the index of the last character that would fit within the width
 * If an ellipsis len is given, it will only return the last character up to this len if the full length cannot be fitted
 * @returns index of next character. if text[index]==0 the whole string fits
 */
static size_t simgraphgl_calc_text_index_for_width(const char *text, scr_coord_val max_width)
{
	size_t max_idx = 0;

	uint8 byte_length = 0;
	uint8 pixel_width = 0;
	scr_coord_val current_offset = 0;

	const char *tmp_text = text;
	while(  simgraphgl_get_next_char_with_metrics( tmp_text, byte_length, pixel_width ) && max_width > ( current_offset + pixel_width )  ) {
		current_offset += pixel_width;
		max_idx += byte_length;
	}
	return max_idx;
}


/**
 * For the previous logical character in the text, returns the character code
 * as well as retrieves the char byte count and the screen pixel width
 * CAUTION : The text pointer recedes to point to the previous logical character
 */
static utf32 simgraphgl_get_prev_char_with_metrics(const char *&text, const char *const text_start, unsigned char &byte_length, unsigned char &pixel_width)
{
	if(  text <= text_start  ) {
		// case : start of text reached or passed -> do not move the pointer backwards
		byte_length = 0;
		pixel_width = 0;
		return 0;
	}

	utf32 char_code;
	// determine the start of the previous logical character
	do {
		--text;
	} while(  text > text_start && ( *text & 0xC0 ) == 0x80  );

	size_t len = 0;
	char_code = utf8_decoder_t::decode( (utf8 const *)text, len );
	byte_length = (uint8)len;
	pixel_width = default_font.get_glyph_advance( char_code );

	return char_code;
}


/* proportional_string_width with a text of a given length
* extended for universal font routines with unicode support
*/
static scr_coord_val simgraphgl_calc_text_width_n(const char *text, size_t len)
{
	uint8 byte_length = 0;
	uint8 pixel_width = 0;
	size_t idx = 0;
	scr_coord_val width = 0;

	while(  simgraphgl_get_next_char_with_metrics( text, byte_length, pixel_width ) && idx < len  ) {
		width += pixel_width;
		idx += byte_length;
	}
	return width;
}


/* display_calc_proportional_multiline_string_len_width
* calculates the width and hieght of a box containing the text inside
*/
static scr_size simgraphgl_calc_multiline_text_size(const char *text)
{
	const font_t *const fnt = &default_font;
	int width = 0;
	bool last_cr = false;

	scr_size size{0,0};

	const utf8 *p = reinterpret_cast<const utf8 *>( text );
	while(  const utf32 iUnicode = utf8_decoder_t::decode( p )  ) {

		if(  iUnicode == '\n'  ) {
			// new line: record max width
			size.w = max( size.w, width );
			size.h += LINESPACE;
			width = 0;
			last_cr = true;
			continue;
		}
		last_cr = false;
		width += fnt->get_glyph_advance( iUnicode );
	}

	size.w = max( size.w, width );
	if(  !last_cr  ) {
		// extra CR of the last was not already a CR
		size.h += LINESPACE;
	}

	return size;
}


/**
 * len parameter added - use -1 for previous behaviour.
 * completely renovated for unicode and 10 bit width and variable height
 */
static scr_coord_val simgraphgl_draw_text_clipped_n(scr_coord_val x, scr_coord_val y, const char* txt, control_alignment_t flags, const PIXVAL color, bool /*dirty*/, sint32 len  CLIP_NUM_DEF)
{
	assert( simgraph_main_thread == pthread_self() );
	scr_coord_val cL, cR, cT, cB;

	// TAKE CARE: Clipping area may be larger than actual screen size
	if(  ( flags & DT_CLIP )  ) {
		cL = CR.clip_rect.x;
		cR = CR.clip_rect.xx;
		cT = CR.clip_rect.y;
		cB = CR.clip_rect.yy;
	}
	else {
		cL = 0;
		cR = disp_width;
		cT = 0;
		cB = disp_height;
	}

	if(  len < 0  ) {
		// don't know len yet
		len = 0x7FFF;
	}

	// adapt x-coordinate for alignment
	switch( flags & ( ALIGN_LEFT | ALIGN_CENTER_H | ALIGN_RIGHT ) ) {
		case ALIGN_LEFT:
			// nothing to do
			break;

		case ALIGN_CENTER_H:
			x -= simgraphgl_calc_text_width_n( txt, len ) / 2;
			break;

		case ALIGN_RIGHT:
			x -= simgraphgl_calc_text_width_n( txt, len );
			break;
	}

	// still something to display?
	const font_t *const fnt = &default_font;

	if(  x >= cR || y >= cB || y + fnt->get_linespace() <= cT  ) {
		// nothing to display
		return 0;
	}

	// store the initial x (for dirty marking)
	const scr_coord_val x0 = x;

	// big loop, draw char by char
	utf8_decoder_t decoder( (utf8 const *)txt );
	size_t iTextPos = 0; // pointer on text position

	while(  iTextPos < (size_t)len && decoder.has_next()  ) {
		// decode char
		utf32 c = decoder.next();
		iTextPos = decoder.get_position() - (utf8 const *)txt;

		if(  c == '\n'  ) {
			if (!decoder.has_next()) {
				// omit NL at end of line only
				break;
			}
			// replace with space
			c = 32;
		}
		// print unknown character?
		else if(  !fnt->is_valid_glyph( c )  ) {
			c = 0;
		}

		//todo: what are we supposed to do with it? seems to be the upper border of valid glyph data
		//const uint8 glyph_yoffset = std::min(fnt->get_glyph_yoffset(c), (uint8)y_offset);
		// do the display

		{
			const font_t::glyph_t &glyph = fnt->get_glyph( c );
			scr_coord_val tx = 0;
			scr_coord_val sx = x + glyph.left;
			scr_coord_val w = glyph.width;
			scr_coord_val rw = w;
			if(  sx < cL  ) {
				tx += cL - sx;
				w -= cL - sx;
				sx += cL - sx;
			}
			if(  sx + w > cR  ) {
				w = cR - sx;
			}
			scr_coord_val ty = 0;
			scr_coord_val sy = y + glyph.top;
			scr_coord_val h = glyph.height;
			scr_coord_val rh = h;

			if(  sy < cT  ) {
				ty += cT - sy;
				h -= cT - sy;
				sy += cT - sy;
			}
			if(  sy + h > cB  ) {
				h = cB - sy;
			}

			if(  w > 0 && h > 0  ) {
				GLfloat glx = 0, gly = 0, glw = 0, glh = 0;
				TextureAtlas_Texname texname = getGlyphTex( c, fnt,
				                               glx, gly,
				                               glw, glh );

				DrawCommandKey cmdkey;
				cmdkey.cr.poly_active = 0;
				cmdkey.tex = texname;
				cmdkey.rgbmap_tex = invalidTexname();
				cmdkey.alphatex = invalidTexname();
				cmdkey.uses_tex = 1;
				cmdkey.uses_rgbmap_tex = 0;
				cmdkey.uses_alphatex = 0;
				queueDrawCommand( cmdkey,
				                  sx,
				                  sy,
				                  sx + w,
				                  sy + h,
				                  glx + tx / float( rw ) * glw,
				                  gly + ty / float( rh ) * glh,
				                  glx + ( tx + w ) / float( rw ) * glw,
				                  gly + ( ty + h ) / float( rh ) * glh,
				                  0, 0, 0, 0,
				                  makeColor( 0, 0, 0, 1 ),
				                  makeColor_rgb( color )
				                  CLIP_NUM_PAR
				                );
			}
		}

		x += fnt->get_glyph_advance( c );

	}

	// warning: actual len might be longer, due to clipping!
	return x - x0;
}


/// Displays a string which is abbreviated by the (language specific) ellipsis character if too wide
/// If enough space is given then it just displays the full string
static void simgraphgl_draw_text_ellipsis_shadowed(scr_rect r, const char *text, int align, const PIXVAL color, const bool dirty, bool shadowed, PIXVAL shadow_color)
{
	assert( simgraph_main_thread == pthread_self() );
	const scr_coord_val ellipsis_width = translator::get_lang()->ellipsis_width;
	const scr_coord_val max_screen_width = r.w;
	size_t max_idx = 0;

	uint8 byte_length = 0;
	uint8 pixel_width = 0;
	scr_coord_val current_offset = 0;

	if(  align & ALIGN_CENTER_V  ) {
		r.y += ( r.h - LINESPACE ) / 2;
		align &= ~ALIGN_CENTER_V;
	}

	const char *tmp_text = text;
	while(  simgraphgl_get_next_char_with_metrics( tmp_text, byte_length, pixel_width ) && max_screen_width >= ( current_offset + ellipsis_width + pixel_width )  ) {
		current_offset += pixel_width;
		max_idx += byte_length;
	}
	size_t max_idx_before_ellipsis = max_idx;
	scr_coord_val max_offset_before_ellipsis = current_offset;

	// now check if the text would fit completely
	if(  ellipsis_width && pixel_width > 0  ) {
		// only when while above failed because of exceeding length
		current_offset += pixel_width;
		max_idx += byte_length;
		// check the rest ...
		while(  simgraphgl_get_next_char_with_metrics( tmp_text, byte_length, pixel_width ) && max_screen_width >= ( current_offset + pixel_width )  ) {
			current_offset += pixel_width;
			max_idx += byte_length;
		}
		// if it does not fit
		if(  max_screen_width < ( current_offset + pixel_width )  ) {
			scr_coord_val w = 0;
			// since we know the length already, we try to center the text with the remaining pixels of the last character
			if(  align & ALIGN_CENTER_H  ) {
				w = ( max_screen_width - max_offset_before_ellipsis - ellipsis_width ) / 2;
			}
			if(  shadowed  ) {
				simgraphgl_draw_text_clipped_n( r.x + w + 1, r.y + 1, text, ALIGN_LEFT | DT_CLIP, shadow_color, dirty, max_idx_before_ellipsis  CLIP_NUM_DEFAULT );
			}
			w += simgraphgl_draw_text_clipped_n( r.x + w, r.y, text, ALIGN_LEFT | DT_CLIP, color, dirty, max_idx_before_ellipsis  CLIP_NUM_DEFAULT );

			if(  shadowed  ) {
				simgraphgl_draw_text_clipped_n( r.x + w + 1, r.y + 1, translator::translate( "..." ), ALIGN_LEFT | DT_CLIP, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
			}

			simgraphgl_draw_text_clipped_n( r.x + w, r.y, translator::translate( "..." ), ALIGN_LEFT | DT_CLIP, color, dirty, -1  CLIP_NUM_DEFAULT );
			return;
		}
		else {
			// if this fits, end of string
			max_idx += byte_length;
			current_offset += pixel_width;
		}
	}
	switch( align & ALIGN_RIGHT ) {
		case ALIGN_CENTER_H:
			r.x += ( max_screen_width - current_offset ) / 2;
			break;
		case ALIGN_RIGHT:
			r.x += max_screen_width - current_offset;
		default: ;
	}
	if(  shadowed  ) {
		simgraphgl_draw_text_clipped_n( r.x + 1, r.y + 1, text, ALIGN_LEFT | DT_CLIP, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
	}
	simgraphgl_draw_text_clipped_n( r.x, r.y, text, ALIGN_LEFT | DT_CLIP, color, dirty, -1  CLIP_NUM_DEFAULT );
}


/**
 * Draw shaded rectangle using direct color values
 */
static void simgraphgl_draw_box3d(scr_coord_val x1, scr_coord_val y1, scr_coord_val w, scr_coord_val h, PIXVAL tl_color, PIXVAL rd_color, bool dirty)
{
	assert( simgraph_main_thread == pthread_self() );
	simgraphgl_draw_rect( x1, y1,         w, 1, tl_color, dirty );
	simgraphgl_draw_rect( x1, y1 + h - 1, w, 1, rd_color, dirty );

	h -= 2;

	simgraphgl_draw_vline( x1,         y1 + 1, h, tl_color, dirty );
	simgraphgl_draw_vline( x1 + w - 1, y1 + 1, h, rd_color, dirty );
}


static void simgraphgl_draw_text_outlined(scr_coord_val xpos, scr_coord_val ypos, PIXVAL text_color, PIXVAL shadow_color, const char *text, int dirty)
{
	const int flags = ALIGN_LEFT | DT_CLIP;
	simgraphgl_draw_text_clipped_n( xpos - 1, ypos    , text, flags, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
	simgraphgl_draw_text_clipped_n( xpos + 1, ypos + 2, text, flags, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
	simgraphgl_draw_text_clipped_n( xpos,     ypos + 1, text, flags, text_color,   dirty, -1  CLIP_NUM_DEFAULT );
}


static void simgraphgl_draw_text_shadowed(scr_coord_val xpos, scr_coord_val ypos, PIXVAL text_color, PIXVAL shadow_color, const char *text, int dirty)
{
	const int flags = ALIGN_LEFT | DT_CLIP;
	simgraphgl_draw_text_clipped_n( xpos + 1, ypos + 1 + ( 12 - LINESPACE ) / 2, text, flags, shadow_color, dirty, -1  CLIP_NUM_DEFAULT );
	simgraphgl_draw_text_clipped_n( xpos,     ypos +     ( 12 - LINESPACE ) / 2, text, flags, text_color,   dirty, -1  CLIP_NUM_DEFAULT );
}


/**
 * Draw shaded rectangle using direct color values
 */
static void simgraphgl_draw_box3d_clipped(scr_coord_val x1, scr_coord_val y1, scr_coord_val w, scr_coord_val h, PIXVAL tl_color, PIXVAL rd_color)
{
	simgraphgl_draw_rect_clipped( x1, y1,         w, 1, tl_color, true  CLIP_NUM_DEFAULT );
	simgraphgl_draw_rect_clipped( x1, y1 + h - 1, w, 1, rd_color, true  CLIP_NUM_DEFAULT );

	h -= 2;

	simgraphgl_draw_vline_clipped( x1,         y1 + 1, h, tl_color, true  CLIP_NUM_DEFAULT );
	simgraphgl_draw_vline_clipped( x1 + w - 1, y1 + 1, h, rd_color, true  CLIP_NUM_DEFAULT );
}


/**
 * display text in 3d box with clipping
 */
static void simgraphgl_draw_textbox3d_clipped(scr_coord_val xpos, scr_coord_val ypos, FLAGGED_PIXVAL ddd_color, FLAGGED_PIXVAL text_color, const char *text, int dirty  CLIP_NUM_DEF)
{
	const int vpadding = LINESPACE / 7;
	const int hpadding = LINESPACE / 4;

	scr_coord_val width = simgraphgl_calc_text_width_n( text, 0x7FFFu );

	PIXVAL lighter = display_blend_colors_alpha32( ddd_color, gfx->palette_lookup( COL_WHITE ), 8 /* 25% */ );
	PIXVAL darker  = display_blend_colors_alpha32( ddd_color, gfx->palette_lookup( COL_BLACK ), 8 /* 25% */ );

	simgraphgl_draw_rect_clipped( xpos + 1, ypos - vpadding + 1, width + 2 * hpadding - 2, LINESPACE + 2 * vpadding - 1, ddd_color, dirty  CLIP_NUM_PAR );

	gfx->draw_rect_clipped( xpos, ypos - vpadding,             width + 2 * hpadding - 2, 1, lighter, dirty  CLIP_NUM_DEFAULT );
	gfx->draw_rect_clipped( xpos, ypos + LINESPACE + vpadding, width + 2 * hpadding - 2, 1, darker,  dirty  CLIP_NUM_DEFAULT );

	simgraphgl_draw_vline_clipped( xpos,                          ypos - vpadding, LINESPACE + vpadding * 2, lighter, dirty  CLIP_NUM_DEFAULT );
	simgraphgl_draw_vline_clipped( xpos + width + 2*hpadding - 2, ypos - vpadding, LINESPACE + vpadding * 2, darker,  dirty  CLIP_NUM_DEFAULT );

	simgraphgl_draw_text_clipped_n( xpos+hpadding, ypos + 1, text, ALIGN_LEFT | DT_CLIP, text_color, dirty, -1  CLIP_NUM_DEFAULT );
}


/**
 * Draw multiline text
 */
static scr_coord_val simgraphgl_draw_multiline_text(scr_coord_val x, scr_coord_val y, const char *buf, PIXVAL color)
{
	scr_coord_val max_px_len = 0;
	if(  buf != NULL && *buf != '\0'  ) {
		const char *next;

		do {
			next = strchr( buf, '\n' );
			const scr_coord_val px_len = simgraphgl_draw_text_clipped_n(
				x, y, buf,
				ALIGN_LEFT | DT_CLIP, color, true,
				next != NULL ? (int)(size_t)( next - buf ) : -1
				CLIP_NUM_DEFAULT
			);
			if(  px_len > max_px_len  ) {
				max_px_len = px_len;
			}
			y += LINESPACE;
		} while(  (void)( buf = ( next ? next + 1 : NULL ) ), buf != NULL  );
	}
	return max_px_len;
}


static bool line_intersecth(float xa1, float ya1, float xa2, float ya2,
                            float xb1, float xb2, float yb, float &t,
                            bool b_is_bounded = true)
{
	//oa+va*t=ob+vb*s

	float oax = xa1;
	float oay = ya1;
	float obx = xb1;
	float oby = yb;
	float vax = xa2 - xa1;
	float vay = ya2 - ya1;
	float vbx = xb2 - xb1;

	float d = vay * vbx;

	if(  d == 0.0f  ) {
		return false;
	}

	t = ( oby - oay ) * vbx;
	float s = -( obx - oax ) * vay + ( oby - oay ) * vax;

	t /= d;
	s /= d;
	if(  t < 0.0f || t > 1.0f  ) {
		return false;
	}
	if(  !b_is_bounded  ) {
		return true;
	}
	else {
		return s >= 0.0f && s <= 1.0f;
	}
}

static bool line_intersectv(float xa1, float ya1, float xa2, float ya2,
                            float xb, float yb1, float yb2, float &t,
                            bool b_is_bounded = true)
{
	//oa+va*t=ob+vb*s

	float oax = xa1;
	float oay = ya1;
	float obx = xb;
	float oby = yb1;
	float vax = xa2 - xa1;
	float vay = ya2 - ya1;
	float vby = yb2 - yb1;

	float d = -vax * vby;

	if(  d == 0.0f  ) {
		return false;
	}

	t = -obx * vby + oax * vby;
	float s = -obx * vay + oax * vay + ( oby - oay ) * vax;

	t /= d;
	s /= d;
	if(  t < 0.0f || t > 1.0f  ) {
		return false;
	}
	if(  !b_is_bounded  ) {
		return true;
	}
	else {
		return s >= 0.0f && s <= 1.0f;
	}
}

bool clip_line_to_rect(scr_coord_val &line_x1, scr_coord_val &line_y,
                       scr_coord_val &line_x2, scr_coord_val &line_yy,
                       clip_dimension const &rect)
{
	//return false if all of the line has been clipped. line_y <= line_yy.

	//fully enclosed by rect?
	if(  line_x1 >= rect.x && line_x1 < rect.xx &&
	                line_x2 >= rect.x && line_x2 < rect.xx &&
	                line_y >= rect.y && line_yy < rect.yy  ) {
		return true;
	}

	bool intersected = false;

	//now we need to check if the line intersects any of the edges
	//of the clipping rectangle
	float t;
	if(  line_intersectv( line_x1, line_y, line_x2, line_yy,
	                     rect.x, rect.y, rect.yy, t )  ) {
		if(  line_x1 < rect.x  ) {
			//known: line_x1 + (line_x2 - line_x1) * t = rect.x;
			//goal: adjust line_x1,line_y1 so line_x1 == rect.x
			line_y = line_y + ( line_yy - line_y ) * t;
			line_x1 = rect.x;
		}
		else {
			line_yy = line_y + ( line_yy - line_y ) * t;
			line_x2 = rect.x;
		}
		intersected = true;
	}
	if(  line_intersectv( line_x1, line_y, line_x2, line_yy,
	                     rect.xx, rect.y, rect.yy, t )  ) {
		if (  line_x1 >= rect.xx  ) {
			//known: line_x1 + (line_x2 - line_x1) * t = rect.x;
			//goal: adjust line_x1,line_y1 so line_x1 == rect.x
			line_y = line_y + ( line_yy - line_y ) * t;
			line_x1 = rect.xx;
		}
		else {
			line_yy = line_y + ( line_yy - line_y ) * t;
			line_x2 = rect.xx;
		}
		intersected = true;
	}

	if(  line_intersecth( line_x1, line_y, line_x2, line_yy,
	                     rect.x, rect.xx, rect.y, t )  ) {
		line_x1 = line_x1 + ( line_x2 - line_x1 ) * t;
		line_y = rect.y;
		intersected = true;
	}
	if(  line_intersecth( line_x1, line_y, line_x2, line_yy,
	                     rect.x, rect.xx, rect.yy, t )  ) {
		line_x2 = line_x1 + ( line_x2 - line_x1 ) * t;
		line_yy = rect.yy;
		intersected = true;
	}
	return intersected;
}

/**
 * draw line from x,y to xx,yy
 **/
static void simgraphgl_draw_line(const scr_coord_val x, const scr_coord_val y, const scr_coord_val xx, const scr_coord_val yy, const PIXVAL colval)
{
	int dx = xx - x;
	int dy = yy - y;


	DrawCommandKey cmdkey;
	cmdkey.cr.poly_active = 0;
	cmdkey.tex = invalidTexname();
	cmdkey.rgbmap_tex = invalidTexname();
	cmdkey.alphatex = invalidTexname();
	cmdkey.uses_tex = 1;
	cmdkey.uses_rgbmap_tex = 0;
	cmdkey.uses_alphatex = 0;

	//simple case first: the line is aligned with one of the coordinates
	//creating a rectangle.
	if(  dx == 0 || dy == 0  ) {
		scr_coord_val x1 = x < xx ? x : xx;
		scr_coord_val x2 = x < xx ? xx : x;
		scr_coord_val y1 = y < yy ? y : yy;
		scr_coord_val y2 = y < yy ? yy : y;
		if(  x2 >= CR0.clip_rect.x && x1 < CR0.clip_rect.xx && y2 >= CR0.clip_rect.y && y1 < CR0.clip_rect.yy  ) {
			if(  x1 < CR0.clip_rect.x  ) {
				x1 = CR0.clip_rect.x;
			}
			if(  y1 < CR0.clip_rect.y  ) {
				y1 = CR0.clip_rect.y;
			}
			if(  x2 >= CR0.clip_rect.xx  ) {
				x2 = CR0.clip_rect.xx - 1;
			}
			if(  y2 >= CR0.clip_rect.yy  ) {
				y2 = CR0.clip_rect.yy - 1;
			}
			queueDrawCommand( cmdkey,
			                  x1,
			                  y1,
			                  x2 + 1,
			                  y2 + 1,
			                  0, 0, 0, 0,
			                  0, 0, 0, 0,
			                  makeColor( 0, 0, 0, 1 ),
			                  makeColor_rgb( colval & 0xf800 )
			                  CLIP_NUM_DEFAULT
			                );
		}
		return;
	}

	scr_coord_val x1 = y < yy ? x : xx;
	scr_coord_val x2 = y < yy ? xx : x;
	scr_coord_val y1 = y < yy ? y : yy;
	scr_coord_val y2 = y < yy ? yy : y;
	if(  dy < 0  ) {
		dx = -dx;
		dy = -dy;
	}

	/*
	 * we can implement a blocky algorithm and use the above for
	 * outputting line segments(with the performance ramifications that
	 * carries) or issue a small number of quads that result in lines
	 * up to sqrt(2) in width, but possibly antialised.
	 *
	 * tris:
	 * 1      2
	 * +------+a
	 * |    _-|\
	 * |  _-  | \
	 * |_-    |  \
	 *3+      |   \
	 *  \     |    \
	 *   \    |     \b
	 *    \   |      +
	 *     \  |    _-|
	 *      \ |  _-  |
	 *       \|_-    |
	 *     4 c+------+d
	 *
	 *       3+------+ 1
	 *       / -_    |
	 *      /    -_  |
	 *     /       -_|
	 *    /       __-+ 2
	 *   /    __--  / a
	 *4 / __--     /
	 *c+--        /
	 * |-_       /
	 * |  -_    /
	 * |    -_ /
	 *d+------+ b
	 */

	//first, test if any part of the line is inside clip rect.
	//for that, see if both end points are outside of the clip rect(otherwise,
	//there is some part inside)
	if(  !clip_line_to_rect( x1, y1, x2, y2, CR0.clip_rect )  ) {
		return;
	}

	if(  dx > 0 && dy > 0  ) {
		queueDrawCommand( cmdkey,
		                  x1, y1,
		                  x1 + 1, y1,
		                  x1, y1 + 1,
		                  x2, y2 + 1,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor_rgb( colval )
		                  CLIP_NUM_DEFAULT
		                );
		queueDrawCommand( cmdkey,
		                  x1 + 1, y1,
		                  x2 + 1, y2,
		                  x2, y2 + 1,
		                  x2 + 1, y2 + 1,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor_rgb( colval )
		                  CLIP_NUM_DEFAULT
		                );

	}
	if(  dx < 0 && dy > 0  ) {
		queueDrawCommand( cmdkey,
		                  x1 + 1, y1,
		                  x1 + 1, y1 + 1,
		                  x1, y1,
		                  x2, y2,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor_rgb( colval )
		                  CLIP_NUM_DEFAULT
		                );
		queueDrawCommand( cmdkey,
		                  x1 + 1, y1 + 1,
		                  x2 + 1, y2 + 1,
		                  x2, y2,
		                  x2, y2 + 1,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor_rgb( colval )
		                  CLIP_NUM_DEFAULT
		                );

	}
}


//taken from function simgraphgl_draw_line() above, to draw a dotted line: draw=pixels drawn, dontDraw=pixels skipped
static void simgraphgl_draw_line_dotted(const scr_coord_val x, const scr_coord_val y, const scr_coord_val xx, const scr_coord_val yy, const scr_coord_val draw, const scr_coord_val dontDraw, const PIXVAL colval)
{
	float dx = xx - x;
	float dy = yy - y;
	float len = sqrt( dx * dx + dy * dy );
	float fract_len_draw = draw / len;
	float fract_len_seg = ( draw + dontDraw ) / len;
	float xp = x;
	float yp = y;

	float p = 0.0f;
	while(  p <= 1.0f  ) {
		float fd = fract_len_draw;
		if(  fd + p > 1.0f  ) {
			fd = 1.0f - p;
		}
		gfx->draw_line( xp, yp,
		                       xp + dx * fd,
		                       yp + dy * fd,
		                       colval );

		xp += dx * fract_len_seg;
		yp += dy * fract_len_seg;
		p += fract_len_seg;
	}
}


static void simgraphgl_draw_empty_circle(scr_coord_val x0, scr_coord_val  y0, int radius, const PIXVAL colval)
{
	/*
	 * xo=0,yo=radius
	 * xo+xd,yo+yd
	 *
	 * xd²+yd²=seglen²
	 * (xo+xd)²+(yo+yd)²=radius²
	 *
	 * r² = (xo+xd/2)²+(yo+yd/2)²
	 * err = radius-r
	 *
	 * r² = radius²-seglen²/4
	 *
	 * err = radius-sqrt(radius²-(seglen/2)²)
	 *
	 * max_err = 1
	 *
	 * seglen <= sqrt(radius²-(radius-max_err)²)*2
	 *
	 */

	//bail early when we can be sure none is visible
	if(  x0 + radius < CR0.clip_rect.x || x0 - radius >= CR0.clip_rect.xx ||
	                y0 + radius < CR0.clip_rect.y || y0 - radius >= CR0.clip_rect.yy  ) {
		return;
	}

	float max_err = 0.5f;//pixels
	//segments per octant
	int num_segments = ceil( M_PI / sqrt( 2 * radius * max_err - max_err * max_err ) / 8.0f );
	if(  num_segments < 1  ) {
		num_segments = 1;
	}

	scr_coord_val xp = 0, yp = radius;
	float angle = 0.0f;
	for(  int i = 0; i < num_segments; i++  ) {
		angle += M_PI * 2 / 8 / num_segments;
		scr_coord_val x2 = sin( angle ) * radius;
		scr_coord_val y2 = cos( angle ) * radius;
		gfx->draw_line( x0 + xp, y0 + yp,
		                       x0 + x2, y0 + y2, colval );
		gfx->draw_line( x0 + xp, y0 - yp,
		                       x0 + x2, y0 - y2, colval );
		gfx->draw_line( x0 - xp, y0 + yp,
		                       x0 - x2, y0 + y2, colval );
		gfx->draw_line( x0 - xp, y0 - yp,
		                       x0 - x2, y0 - y2, colval );
		gfx->draw_line( x0 + yp, y0 + xp,
		                       x0 + y2, y0 + x2, colval );
		gfx->draw_line( x0 + yp, y0 - xp,
		                       x0 + y2, y0 - x2, colval );
		gfx->draw_line( x0 - yp, y0 + xp,
		                       x0 - y2, y0 + x2, colval );
		gfx->draw_line( x0 - yp, y0 - xp,
		                       x0 - y2, y0 - x2, colval );

		xp = x2;
		yp = y2;
	}
}

struct CornerList {
	struct Corner
	{
		scr_coord p;
		Corner *prev;
		Corner *next;
	};

	Corner store[8];

	Corner *first;
	Corner *next_free;

	CornerList() : first(nullptr), next_free(store) {}

	void addCorner(scr_coord p)
	{
		Corner *c = next_free;
		next_free++;
		c->p = p;
		if(  !first  ) {
			first = c;
			first->next = first;
			first->prev = first;
		}
		else {
			c->prev = first->prev;
			c->next = first;
			first->prev->next = c;
			first->prev = c;
		}
	}

	void insertCorner(Corner *after, scr_coord p)
	{
		Corner *c = next_free;
		next_free++;
		c->p = p;
		c->prev = after;
		c->next = after->next;
		after->next->prev = c;
		after->next = c;
	}

	void removeCorner(Corner *pos)
	{
		if(  pos == first  ) {
			first = pos->next;
		}
		pos->prev->next = pos->next;
		pos->next->prev = pos->prev;
	}

	Corner *getFirstCorner()
	{
		return first;
	}
	Corner *getNextCorner(Corner *pos)
	{
		return pos->next;
	}

	void prepareSplit(Corner *first_split, Corner *last_split)
	{
		if(  first_split->next == last_split  ) {
			//this cannot happen
			assert( false );
			insertCorner( first_split, first_split->p );
			insertCorner( first_split, last_split->p );
		}
		else if(  first_split->next->next == last_split  ) {
			insertCorner( first_split, first_split->next->p );
		}
		else {
			while(  first_split->next->next->next != last_split  ) {
				removeCorner( first_split->next->next );
			}
		}
	}
};

static void display_quad_rgb(scr_coord_val x0, scr_coord_val y0,
                             scr_coord_val x1, scr_coord_val y1,
                             scr_coord_val x2, scr_coord_val y2,
                             scr_coord_val x3, scr_coord_val y3,
                             const PIXVAL colval)
{
	CornerList corners;
	corners.addCorner( scr_coord( x0, y0 ) );
	corners.addCorner( scr_coord( x1, y1 ) );
	corners.addCorner( scr_coord( x3, y3 ) );
	corners.addCorner( scr_coord( x2, y2 ) );

	//point to the point before/after the section that is split off
	CornerList::Corner *first_split = nullptr, *last_split = nullptr;
	CornerList::Corner *cur;
	bool all_outside;

	//intersection by CR0.clip_rect.x
	first_split = nullptr;
	last_split = nullptr;
	cur = corners.first;
	all_outside = true;
	while(  cur  ) {
		//test if the line between this corner and the next is
		//intersected by CR0.clip_rect.x
		if(  cur->p.x >= CR0.clip_rect.x  ) {
			all_outside = false;
		}
		if(  cur->p.x >= CR0.clip_rect.x &&
		                cur->next->p.x < CR0.clip_rect.x  ) {
			first_split = cur;
			cur = cur->next;
			while(  cur  ) {
				if(  cur->p.x < CR0.clip_rect.x &&
				                cur->next->p.x >= CR0.clip_rect.x  ) {
					last_split = cur->next;
					break;
				}
				cur = cur->next;
			}
			break;
		}
		cur = cur->next;
		if(  cur == corners.first  ) {
			break;
		}
	}
	if(  all_outside  ) {
		return;
	}
	if(  first_split && last_split  ) {
		corners.prepareSplit( first_split, last_split );

		first_split->next->p.y = first_split->p.y +
		                         ( first_split->next->p.y - first_split->p.y ) *
		                         ( CR0.clip_rect.x - first_split->p.x ) /
		                         ( first_split->next->p.x - first_split->p.x );
		first_split->next->p.x = CR0.clip_rect.x;

		last_split->prev->p.y = last_split->p.y +
		                        ( last_split->prev->p.y - last_split->p.y ) *
		                        ( CR0.clip_rect.x - last_split->p.x ) /
		                        ( last_split->prev->p.x - last_split->p.x );
		last_split->prev->p.x = CR0.clip_rect.x;
	}

	//intersection by CR0.clip_rect.xx
	first_split = nullptr;
	last_split = nullptr;
	cur = corners.first;
	all_outside = true;
	while(  cur  ) {
		//test if the line between this corner and the next is
		//intersected by CR0.clip_rect.xx
		if(  cur->p.x < CR0.clip_rect.xx  ) {
			all_outside = false;
		}
		if(  cur->p.x < CR0.clip_rect.xx &&
		                cur->next->p.x >= CR0.clip_rect.xx  ) {
			first_split = cur;
			cur = cur->next;
			while(  cur  ) {
				if(  cur->p.x >= CR0.clip_rect.xx &&
				                cur->next->p.x < CR0.clip_rect.xx  ) {
					last_split = cur->next;
					break;
				}
				cur = cur->next;
			}
			break;
		}
		cur = cur->next;
		if(  cur == corners.first  ) {
			break;
		}
	}
	if(  all_outside  ) {
		return;
	}
	if(  first_split && last_split  ) {
		corners.prepareSplit( first_split, last_split );

		first_split->next->p.y = first_split->p.y +
		                         ( first_split->next->p.y - first_split->p.y ) *
		                         ( CR0.clip_rect.xx - first_split->p.x ) /
		                         ( first_split->next->p.x - first_split->p.x );
		first_split->next->p.x = CR0.clip_rect.xx;

		last_split->prev->p.y = last_split->p.y +
		                        ( last_split->prev->p.y - last_split->p.y ) *
		                        ( CR0.clip_rect.xx - last_split->p.x ) /
		                        ( last_split->prev->p.x - last_split->p.x );
		last_split->prev->p.x = CR0.clip_rect.xx;
	}

	//intersection by CR0.clip_rect.y
	first_split = nullptr;
	last_split = nullptr;
	cur = corners.first;
	all_outside = true;
	while(  cur  ) {
		//test if the line between this corner and the next is
		//intersected by CR0.clip_rect.y
		if(  cur->p.y >= CR0.clip_rect.y  ) {
			all_outside = false;
		}
		if(  cur->p.y >= CR0.clip_rect.y &&
		                cur->next->p.y < CR0.clip_rect.y  ) {
			first_split = cur;
			cur = cur->next;
			while(  cur  ) {
				if(  cur->p.y < CR0.clip_rect.y &&
				                cur->next->p.y >= CR0.clip_rect.y  ) {
					last_split = cur->next;
					break;
				}
				cur = cur->next;
			}
			break;
		}
		cur = cur->next;
		if(  cur == corners.first  ) {
			break;
		}
	}
	if(  all_outside  ) {
		return;
	}
	if(  first_split && last_split  ) {
		corners.prepareSplit( first_split, last_split );

		first_split->next->p.x = first_split->p.x +
		                         ( first_split->next->p.x - first_split->p.x ) *
		                         ( CR0.clip_rect.y - first_split->p.y ) /
		                         ( first_split->next->p.y - first_split->p.y );
		first_split->next->p.y = CR0.clip_rect.y;

		last_split->prev->p.x = last_split->p.x +
		                        ( last_split->prev->p.x - last_split->p.x ) *
		                        ( CR0.clip_rect.y - last_split->p.y ) /
		                        ( last_split->prev->p.y - last_split->p.y );
		last_split->prev->p.y = CR0.clip_rect.y;
	}

	//intersection by CR0.clip_rect.yy
	first_split = nullptr;
	last_split = nullptr;
	cur = corners.first;
	all_outside = true;
	while(  cur  ) {
		//test if the line between this corner and the next is
		//intersected by CR0.clip_rect.yy
		if(  cur->p.y < CR0.clip_rect.yy  ) {
			all_outside = false;
		}
		if(  cur->p.y < CR0.clip_rect.yy &&
		                cur->next->p.y >= CR0.clip_rect.yy  ) {
			first_split = cur;
			cur = cur->next;
			while(  cur  ) {
				if(  cur->p.y >= CR0.clip_rect.yy &&
				                cur->next->p.y < CR0.clip_rect.yy  ) {
					last_split = cur->next;
					break;
				}
				cur = cur->next;
			}
			break;
		}
		cur = cur->next;
		if(  cur == corners.first  ) {
			break;
		}
	}
	if(  all_outside  ) {
		return;
	}
	if(  first_split && last_split  ) {
		corners.prepareSplit( first_split, last_split );

		first_split->next->p.x = first_split->p.x +
		                         ( first_split->next->p.x - first_split->p.x ) *
		                         ( CR0.clip_rect.yy - first_split->p.y ) /
		                         ( first_split->next->p.y - first_split->p.y );
		first_split->next->p.y = CR0.clip_rect.yy;

		last_split->prev->p.x = last_split->p.x +
		                        ( last_split->prev->p.x - last_split->p.x ) *
		                        ( CR0.clip_rect.yy - last_split->p.y ) /
		                        ( last_split->prev->p.y - last_split->p.y );
		last_split->prev->p.y = CR0.clip_rect.yy;
	}

	//at this point we either returned because all of the quad ended up outside
	//the clip rect, or we have a polygon with up to 8 corners.

	DrawCommandKey cmdkey;
	cmdkey.cr.poly_active = 0;
	cmdkey.tex = invalidTexname();
	cmdkey.rgbmap_tex = invalidTexname();
	cmdkey.alphatex = invalidTexname();
	cmdkey.uses_tex = 1;
	cmdkey.uses_rgbmap_tex = 0;
	cmdkey.uses_alphatex = 0;

	CornerList::Corner *p1 = corners.first;
	CornerList::Corner *p2 = corners.first->prev;
	while(  true  ) {
		queueDrawCommand( cmdkey,
		                  p1->p.x, p1->p.y,
		                  p1->next->p.x, p1->next->p.y,
		                  p2->p.x, p2->p.y,
		                  p2->prev->p.x, p2->prev->p.y,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  0, 0, 0, 0, 0, 0, 0, 0,
		                  makeColor( 0, 0, 0, 1 ),
		                  makeColor_rgb( colval )
		                  CLIP_NUM_DEFAULT
		                );
		p1 = p1->next;
		if(  p1 == p2  ) {
			break;
		}
		p2 = p2->prev;
		if(  p1 == p2  ) {
			break;
		}
	}
}

static void simgraphgl_draw_filled_circle(scr_coord_val x0, scr_coord_val y0, int radius, const PIXVAL colval)
{
	//bail early when we can be sure none is visible
	if(  x0 + radius < CR0.clip_rect.x || x0 - radius >= CR0.clip_rect.xx ||
	                y0+radius < CR0.clip_rect.y || y0-radius >= CR0.clip_rect.yy  ) {
		return;
	}


	float max_err = 0.5f;//pixels
	//segments per octant
	int num_segments = ceil( M_PI / sqrt( 2 * radius * max_err - max_err * max_err ) / 8.0f );
	if(  num_segments < 1  ) {
		num_segments = 1;
	}

	scr_coord_val xp = 0, yp = radius;
	float angle = 0.0f;
	for(  int i = 0; i < num_segments; i++  ) {
		angle += M_PI * 2 / 8 / num_segments;
		scr_coord_val x2 = sin( angle ) * radius;
		scr_coord_val y2 = cos( angle ) * radius;

		display_quad_rgb( x0 - xp, y0 - yp,
		                  x0 + xp, y0 - yp,
		                  x0 - x2, y0 - y2,
		                  x0 + x2, y0 - y2,
		                  colval );

		display_quad_rgb( x0 - x2, y0 + y2,
		                  x0 + x2, y0 + y2,
		                  x0 - xp, y0 + yp,
		                  x0 + xp, y0 + yp,
		                  colval );

		display_quad_rgb( x0 - yp, y0 - xp,
		                  x0 - yp, y0 + xp,
		                  x0 - y2, y0 - x2,
		                  x0 - y2, y0 + x2,
		                  colval );

		display_quad_rgb( x0 + y2, y0 - x2,
		                  x0 + y2, y0 + x2,
		                  x0 + yp, y0 - xp,
		                  x0 + yp, y0 + xp,
		                  colval );

		xp = x2;
		yp = y2;
	}

	display_fb_internal( x0 - xp, y0 - yp, xp * 2, yp * 2, colval,
	                     CR0.clip_rect.x, CR0.clip_rect.xx, CR0.clip_rect.y, CR0.clip_rect.yy );
}


static void simgraphgl_draw_signal_direction(scr_coord_val x, scr_coord_val y, uint8 way_dir, uint8 sig_dir, PIXVAL col1, PIXVAL col1_dark, bool is_diagonal, uint8 slope)
{
	uint8 width        = is_diagonal ? g_simgraphgl.current_tile_raster_width / 6 * 0.353 : g_simgraphgl.current_tile_raster_width / 6;
	const uint8 height = is_diagonal ? g_simgraphgl.current_tile_raster_width / 6 * 0.353 : g_simgraphgl.current_tile_raster_width / 12;
	const uint8 thickness = max( g_simgraphgl.current_tile_raster_width / 36, 2 );

	x += g_simgraphgl.current_tile_raster_width / 2;
	y += ( g_simgraphgl.current_tile_raster_width * 9 ) / 16;

	if(  is_diagonal  ) {

		if(  way_dir == ribi_t::northeast || way_dir == ribi_t::southwest  ) {
			// vertical
			x += ( way_dir == ribi_t::northeast ) ? g_simgraphgl.current_tile_raster_width / 4 : ( - g_simgraphgl.current_tile_raster_width / 4 );
			y += g_simgraphgl.current_tile_raster_width / 16;
			width = width << 2; // 4x

			// upper
			for(  uint8 xoff = 0; xoff < width / 2; xoff++  ) {
				const uint8 yoff = (uint8)( ( xoff + 1 ) / 2 );
				// up
				if(  sig_dir & ribi_t::east || sig_dir & ribi_t::south  ) {
					simgraphgl_draw_vline_clipped( x + xoff, y + yoff, width / 4 - yoff, col1, true  CLIP_NUM_DEFAULT );
					simgraphgl_draw_vline_clipped( x - xoff - 1, y + yoff, width / 4 - yoff, col1, true  CLIP_NUM_DEFAULT );
				}
				// down
				if(  sig_dir & ribi_t::west || sig_dir & ribi_t::north  ) {
					simgraphgl_draw_vline_clipped( x + xoff,   y + g_simgraphgl.current_tile_raster_width / 6,              width / 4 - yoff, col1,      true  CLIP_NUM_DEFAULT );
					simgraphgl_draw_vline_clipped( x + xoff,   y + g_simgraphgl.current_tile_raster_width / 6 + width / 4 - yoff, thickness,    col1_dark, true  CLIP_NUM_DEFAULT );
					simgraphgl_draw_vline_clipped( x - xoff - 1, y + g_simgraphgl.current_tile_raster_width / 6,              width / 4 - yoff, col1,      true  CLIP_NUM_DEFAULT );
					simgraphgl_draw_vline_clipped( x - xoff - 1, y + g_simgraphgl.current_tile_raster_width / 6 + width / 4 - yoff, thickness,    col1_dark, true  CLIP_NUM_DEFAULT );
				}
			}
			// up
			if(  sig_dir & ribi_t::east || sig_dir & ribi_t::south  ) {
				gfx->draw_rect_clipped( x - width / 2, y + width / 4, width, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
			}
		}
		else {
			// horizontal
			y -= g_simgraphgl.current_tile_raster_width / 12;
			if(  way_dir == ribi_t::southeast  ) {
				y += g_simgraphgl.current_tile_raster_width / 4;
			}

			for(  uint8 xoff = 0; xoff < width * 2; xoff++  ) {
				const uint8 h = width * 2 - (scr_coord_val)( xoff + 1 );
				// left
				if(  sig_dir & ribi_t::north || sig_dir & ribi_t::east  ) {
					simgraphgl_draw_vline_clipped( x - xoff - width * 2, y + (scr_coord_val)( ( xoff + 1 ) / 2 ),   h,         col1,      true  CLIP_NUM_DEFAULT );
					simgraphgl_draw_vline_clipped( x - xoff - width * 2, y + (scr_coord_val)( ( xoff + 1 ) / 2 ) + h, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
				}
				// right
				if(  sig_dir & ribi_t::south || sig_dir & ribi_t::west  ) {
					simgraphgl_draw_vline_clipped( x + xoff + width * 2, y + (scr_coord_val)( ( xoff + 1 ) / 2 ),   h,         col1,      true  CLIP_NUM_DEFAULT );
					simgraphgl_draw_vline_clipped( x + xoff + width * 2, y + (scr_coord_val)( ( xoff + 1 ) / 2 ) + h, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
				}
			}
		}
	}
	else {
		if(  sig_dir & ribi_t::south  ) {
			// upper right
			scr_coord_val slope_offset_y = corner_se( slope ) * TILE_HEIGHT_STEP;
			for(  uint8 xoff = 0; xoff < width; xoff++  ) {
				simgraphgl_draw_vline_clipped( x + xoff, y - slope_offset_y, (scr_coord_val)( xoff / 2 ) + 1, col1, true  CLIP_NUM_DEFAULT );
				simgraphgl_draw_vline_clipped( x + xoff, y - slope_offset_y + (scr_coord_val)( xoff / 2 ) + 1, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
			}
		}
		if(  sig_dir & ribi_t::east  ) {
			scr_coord_val slope_offset_y = corner_se( slope ) * TILE_HEIGHT_STEP;
			for(  uint8 xoff = 0; xoff < width; xoff++  ) {
				simgraphgl_draw_vline_clipped( x - xoff - 1, y - slope_offset_y, (scr_coord_val)( xoff / 2 ) + 1, col1, true  CLIP_NUM_DEFAULT );
				simgraphgl_draw_vline_clipped( x - xoff - 1, y - slope_offset_y + (scr_coord_val)( xoff / 2 ) + 1, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
			}
		}
		if(  sig_dir & ribi_t::west  ) {
			scr_coord_val slope_offset_y = corner_nw( slope ) * TILE_HEIGHT_STEP;
			for(  uint8 xoff = 0; xoff < width; xoff++  ) {
				simgraphgl_draw_vline_clipped( x + xoff, y - slope_offset_y + height * 2 - (scr_coord_val)( xoff / 2 ) + 1, (scr_coord_val)( xoff / 2 ) + 1, col1, true  CLIP_NUM_DEFAULT );
				simgraphgl_draw_vline_clipped( x + xoff, y - slope_offset_y + height * 2 + 1, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
			}
		}
		if(  sig_dir & ribi_t::north  ) {
			scr_coord_val slope_offset_y = corner_nw( slope ) * TILE_HEIGHT_STEP;
			for(  uint8 xoff = 0; xoff < width; xoff++  ) {
				simgraphgl_draw_vline_clipped( x - xoff - 1, y - slope_offset_y + height * 2 - (scr_coord_val)( xoff / 2 ) + 1, (scr_coord_val)( xoff / 2 ) + 1, col1, true  CLIP_NUM_DEFAULT );
				simgraphgl_draw_vline_clipped( x - xoff - 1, y - slope_offset_y + height * 2 + 1, thickness, col1_dark, true  CLIP_NUM_DEFAULT );
			}
		}
	}
}


/**
 * Print a bezier curve between points A and B
 * @param Ax,Ay start coordinate of Bezier curve
 * @param Bx,By end coordinate of Bezier curve
 * @param ADx,ADy vector for start direction of curve
 * @param BDx,BDy vector for end direction of Bezier curve
 * @param colore color for curve to be drawn
 * @param draw for dotted lines, how many pixels to be drawn (leave 0 for solid line)
 * @param dontDraw for dotted lines, how many pixels to not be drawn (leave 0 for solid line)
 */
static void simgraphgl_draw_bezier(scr_coord_val Ax, scr_coord_val Ay, scr_coord_val Bx, scr_coord_val By, scr_coord_val ADx, scr_coord_val ADy, scr_coord_val BDx, scr_coord_val BDy, const PIXVAL colore, scr_coord_val draw, scr_coord_val dontDraw)
{
	scr_coord_val Cx, Cy, Dx, Dy;
	Cx = Ax + ADx;
	Cy = Ay + ADy;
	Dx = Bx + BDx;
	Dy = By + BDy;

	/* float a,b,rx,ry,oldx,oldy;
	for (float t=0.0;t<=1;t+=0.05)
	{
		a = t;
		b = 1.0 - t;
		if (t>0.0)
		{
			oldx=rx;
			oldy=ry;
		}
		rx = Ax*b*b*b + 3*Cx*b*b*a + 3*Dx*b*a*a + Bx*a*a*a;
		ry = Ay*b*b*b + 3*Cy*b*b*a + 3*Dy*b*a*a + By*a*a*a;
		if (t>0.0)
			if (!draw && !dontDraw)
				simgraphgl_draw_line(rx,ry,oldx,oldy,colore);
			else
				display_direct_line_dotted_rgb(rx,ry,oldx,oldy,draw,dontDraw,colore);
	  }
	*/

	sint32 rx = Ax * 32 * 32 * 32; // init with a=0, b=32
	sint32 ry = Ay * 32 * 32 * 32; // init with a=0, b=32

	// fixed point: we cycle between 0 and 32, rather than 0 and 1
	for(  sint32 a = 1; a <= 32; a++  ) {
		const sint32 b = 32 - a;
		const sint32 oldx = rx;
		const sint32 oldy = ry;
		rx = Ax * b * b * b + 3 * Cx * b * b * a + 3 * Dx * b * a * a + Bx * a * a * a;
		ry = Ay * b * b * b + 3 * Cy * b * b * a + 3 * Dy * b * a * a + By * a * a * a;
		// fixed point: due to cycling between 0 and 32 (1<<5), we divide by 32^3 == 1<<15 because of cubic interpolation
		if(  !dontDraw  ) {
			gfx->draw_line( rx >> 15, ry >> 15, oldx >> 15, oldy >> 15, colore );
		}
		else {
			gfx->draw_line_dotted( rx >> 15, ry >> 15, oldx >> 15, oldy >> 15, draw, dontDraw, colore );
		}
	}
}



// Only right facing at the moment
static void simgraphgl_draw_right_triangle(scr_coord_val x, scr_coord_val y, scr_coord_val height, const PIXVAL colval, const bool dirty)
{
	y += ( height / 2 );
	while(  height > 0  ) {
		simgraphgl_draw_vline( x, y - ( height / 2 ), height, colval, dirty );
		x++;
		height -= 2;
	}
}



// ------------------- other support routines that actually interface with the OS -----------------


/**
 * copies only the changed areas to the screen using the "tile dirty buffer"
 * To get large changes, actually the current and the previous one is used.
 */
static void simgraphgl_flush_framebuffer()
{
	assert( simgraph_main_thread == pthread_self() );
	flushDrawCommands();
	dr_textur( 0, 0, disp_width, disp_height );
}


/**
 * Turn mouse pointer visible/invisible
 */
static void simgraphgl_set_cursor_visible(bool show)
{
#ifdef USE_SOFTPOINTER
	softpointer = show;
#else
	show_pointer( show );
#endif
}


/**
 * mouse pointer image
 */
static void simgraphgl_set_default_cursor(int cursor_id)
{
	standard_pointer = cursor_id;
}


/**
 * mouse pointer image
 */
static void simgraphgl_set_show_load_cursor(bool show)
{
#ifdef USE_SOFTPOINTER
	softpointer = !show;
#else
	set_pointer( show );
#endif
}


static int inited = false;

static GLuint compileShader(GLuint type, char const *source, int length, char const *name)
{
	GLuint shader = glCreateShader( type );
	GLint result;

	glShaderSource( shader, 1, &source, &length );
	glCompileShader( shader );
	glGetShaderiv( shader, GL_COMPILE_STATUS, &result );
	if(  result == GL_FALSE  ) {
		char info[65536];
		GLsizei len;
		glGetShaderInfoLog( shader, sizeof(info), &len, info );
		fputs( info, stderr );

		glDeleteShader( shader );
		shader = 0;
		dbg->fatal( "compileShader", "Failed to compile shader %s", name );
	}
	return shader;
}

static GLuint linkProgram(GLuint vertex, GLuint fragment, char const *name)
{
	GLuint program = glCreateProgram();
	GLint result;

	glAttachShader( program, vertex );
	glAttachShader( program, fragment );

	glLinkProgram( program );
	glGetProgramiv( program, GL_LINK_STATUS, &result );
	if(  result == GL_FALSE  ) {
		char info[65536];
		GLsizei len;
		glGetProgramInfoLog( program, sizeof(info), &len, info );
		fputs( info, stderr );

		glDeleteProgram( program );
		program = 0;
		dbg->fatal( "linkProgram", "Failed to link %s", name );
	}

	return program;
}

/**
 * Initialises the graphics module
 */
static bool simgraphgl_init(scr_size window_size, sint16 full_screen)
{
	simgraph_main_thread = pthread_self();
	disp_actual_width = window_size.w;
	disp_height = window_size.h;

	// get real width from os-dependent routines
	disp_width = dr_os_open( window_size, full_screen );
	if(  disp_width <= 0  ) {
		dr_fatal_notify( "Cannot open window!" );
		return false;
	}

	dr_textur_init();
	inited = true;


	GLuint combined_fragmentShader;
	GLuint combined_vertexShader;

	combined_fragmentShader = compileShader(
	                GL_FRAGMENT_SHADER,
	                combined_fragmentShaderText,
	                sizeof(combined_fragmentShaderText),
	                "combined fragment shader" );
	combined_vertexShader = compileShader(
	                GL_VERTEX_SHADER,
	                combined_vertexShaderText,
	                sizeof(combined_vertexShaderText),
	                "combined vertex shader" );


	combined_program = linkProgram( combined_vertexShader,
	                                combined_fragmentShader,
	                                "combined program" );

	glDeleteShader( combined_fragmentShader );
	glDeleteShader( combined_vertexShader );

	combined_s_texColor_Location = glGetUniformLocation( combined_program, "s_texColor" );
	combined_s_texRGBMap_Location = glGetUniformLocation( combined_program, "s_texRGBMap" );
	combined_s_texAlpha_Location = glGetUniformLocation( combined_program, "s_texAlpha" );
	combined_u_MVP_Location = glGetUniformLocation( combined_program, "u_MVP" );
	combined_a_position_Location = glGetAttribLocation( combined_program, "a_position" );
	combined_a_alpha_coord_Location = glGetAttribLocation( combined_program, "a_alpha_coord" );
	combined_a_color_coord_Location = glGetAttribLocation( combined_program, "a_color_coord" );
	combined_a_color_Location = glGetAttribLocation( combined_program, "a_color" );
	combined_a_alphaMask_Location = glGetAttribLocation( combined_program, "a_alphaMask" );


	GLuint stencil_fragmentShader;
	GLuint stencil_vertexShader;

	stencil_fragmentShader = compileShader(
	                GL_FRAGMENT_SHADER,
	                stencil_fragmentShaderText,
	                sizeof(stencil_fragmentShaderText),
	                "stencil fragment shader" );
	stencil_vertexShader = compileShader(
	                GL_VERTEX_SHADER,
	                stencil_vertexShaderText,
	                sizeof(stencil_vertexShaderText),
	                "stencil vertex shader" );


	stencil_program = linkProgram( stencil_vertexShader,
	                               stencil_fragmentShader,
				       "stencil program" );

	glDeleteShader( stencil_fragmentShader );
	glDeleteShader( stencil_vertexShader );

	stencil_u_MVP_Location = glGetUniformLocation( stencil_program, "u_MVP" );
	stencil_a_position_Location = glGetAttribLocation( stencil_program, "a_position" );


	GLuint copy_fragmentShader;
	GLuint copy_vertexShader;

	copy_fragmentShader = compileShader(
	                GL_FRAGMENT_SHADER,
	                copy_fragmentShaderText,
	                sizeof( copy_fragmentShaderText ),
	                "copy fragment shader" );
	copy_vertexShader = compileShader(
	                GL_VERTEX_SHADER,
	                copy_vertexShaderText,
	                sizeof( copy_vertexShaderText ),
	                "copy vertex shader" );

	copy_program = linkProgram( copy_vertexShader,
	                            copy_fragmentShader,
	                            "copy program" );

	glDeleteShader( copy_fragmentShader );
	glDeleteShader( copy_vertexShader );

	copy_s_texColor_Location = glGetUniformLocation( copy_program, "s_texColor" );
	copy_u_MVP_Location = glGetUniformLocation( copy_program, "u_MVP" );
	copy_a_color_coord_Location = glGetAttribLocation( copy_program, "a_color_coord" );
	copy_a_position_Location = glGetAttribLocation( copy_program, "a_position" );


	// init, load, and check fonts
	if(  !gfx->load_font( env_t::fontname.c_str(), false )  ) {
		env_t::fontname = dr_get_system_font();
		if(  !gfx->load_font( env_t::fontname.c_str(), false )  ) {
			env_t::fontname = FONT_PATH_X "cyr.bdf";
			if(  !gfx->load_font( env_t::fontname.c_str(), false )  ) {
				dr_fatal_notify( "No fonts found!" );
				return false;
			}
		}
	}

	// init player colors
	for(  int i = 0; i < MAX_PLAYER_COUNT; i++  ) {
		player_offsets[i][0] = i * 8;
		player_offsets[i][1] = i * 8 + 24;
	}

	simgraphgl_set_clip_rect( 0, 0, disp_width, disp_height  CLIP_NUM_DEFAULT, false );

	// Calculate daylight rgbmap and save it for unshaded tile drawing
	player_day = 0;
	simgraphgl_set_daynight_level( 0 );
	memcpy( specialcolormap_all_day, specialcolormap_day_night, 256 * sizeof(PIXVAL) );
	memcpy( rgbmap_all_day, rgbmap_day_night, RGBMAPSIZE * sizeof(PIXVAL) );
	assert( simgraph_main_thread == pthread_self() );
	updateRGBMap( rgbmap_all_day_tex, rgbmap_all_day, 0 );

	glGenBuffers( 1, &gl_indices_buffer_name );
	glBindBuffer( GL_ELEMENT_ARRAY_BUFFER, gl_indices_buffer_name );

	std::vector<GLushort> indices;

	indices.reserve( gl_max_commands * 6 - 2 );

	for(  unsigned int i = 0; i < gl_max_commands; i++  ) {
		if(  i != 0  ) {
			//readd the previous vertices to make the triangles invalid
			//this results in the last valid tri being -3,-2,-1
			//then follow -2,-1,-1; -1,-1,0; -1,0,0; 0,0,1
			//then the first valid tri again: 0,1,2

			indices.emplace_back( i * 4 - 1 );
			indices.emplace_back( i * 4 );
		}

		indices.emplace_back( i * 4 );
		indices.emplace_back( i * 4 + 1 );
		indices.emplace_back( i * 4 + 2 );
		indices.emplace_back( i * 4 + 3 );
	}
	glBufferData( GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(GLushort), indices.data(), GL_STATIC_DRAW );

	glGenBuffers( 1, &gl_vertices_buffer_name );
	glGenBuffers( 1, &gl_stencil_vertices_buffer_name );
	glGenBuffers( 1, &gl_copy_vertices_buffer_name );

	drawCommandBatches.clear();

	dbg->message( "simgraph_init", "Init done." );
	fflush( NULL );

	return true;
}


/**
 * Check if the graphic module already was initialized.
 */
static bool simgraphgl_is_display_init()
{
	return inited && default_font.is_loaded();
}


/**
 * Close the Graphic module
 */
static void simgraphgl_exit()
{
	assert( simgraph_main_thread == pthread_self() );
	rgbaatlas.clear();
	charatlas.clear();
	arrayatlas.clear();
	rgbmap_cache.clear();

	gfx->free_all_images_above( 0 );
	images.clear();

	glDeleteBuffers( 1, &gl_copy_vertices_buffer_name );
	glDeleteBuffers( 1, &gl_indices_buffer_name );
	glDeleteBuffers( 1, &gl_vertices_buffer_name );
	glDeleteBuffers( 1, &gl_stencil_vertices_buffer_name );
	glDeleteProgram( stencil_program );
	glDeleteProgram( combined_program );
	glDeleteProgram( copy_program );

	dr_os_close();
}


/* changes display size
 */
static void simgraphgl_on_window_resized(scr_size new_window_size)
{
	assert( simgraph_main_thread == pthread_self() );
	disp_actual_width = max( 16, new_window_size.w );
	if(  new_window_size.h <= 0  ) {
		new_window_size.h = 64;
	}
	// only resize, if internal values are different
	if(  disp_width != new_window_size.w || disp_height != new_window_size.h  ) {
		scr_coord_val new_pitch = dr_textur_resize( NULL, new_window_size.w, new_window_size.h );
		if(  new_pitch != disp_width || disp_height != new_window_size.h  ) {
			disp_width = new_pitch;
			disp_height = new_window_size.h;

			gfx->set_clip_rect( 0, 0, disp_actual_width, disp_height  CLIP_NUM_DEFAULT, false );
		}
	}
}


/**
 * Take Screenshot
 */
static bool simgraphgl_take_screenshot(const scr_rect &area, const char *filename)
{
	assert( simgraph_main_thread == pthread_self() );
	// now save the screenshot
	scr_rect clipped_area = area;
	clipped_area.clip( scr_rect( 0, 0, disp_actual_width, disp_height ) );

	raw_image_t img( clipped_area.w, clipped_area.h, raw_image_t::FMT_RGB888 );

	flushDrawCommands();
#if 0
	for(  scr_coord_val y = 0; y < clipped_area.h; ++y  ) {
		uint8 *dst = img.access_pixel( 0, y );
		const PIXVAL *row = textur + ( clipped_area.x + 0 ) + ( clipped_area.y + y ) * disp_width;

		for(  scr_coord_val x = 0; x < clipped_area.w; ++x  ) {
			const rgb888_t pixel = pixval_to_rgb888( *row++ );
			*dst++ = pixel.r;
			*dst++ = pixel.g;
			*dst++ = pixel.b;
		}
	}
#endif
	return img.write_png( filename );
}

void simgraphgl_CopyTexBufferToBuffer( GLuint dstBuffer, GLuint srcBuffer,
                                       GLuint srcTex, int width, int height,
                                       float /*x_scale*/, float /*y_scale*/ )
{
	glBindFramebuffer( GL_READ_FRAMEBUFFER, srcBuffer );
	glBindFramebuffer( GL_DRAW_FRAMEBUFFER, dstBuffer );
	glDisable( GL_BLEND );
#if 1
	(void)width;
	(void)height;
	glEnable( GL_TEXTURE_2D );
	glActiveTextureARB( GL_TEXTURE0_ARB );
	glBindTexture( GL_TEXTURE_2D, srcTex );
	glClear( GL_COLOR_BUFFER_BIT );
	glDisable( GL_DEPTH_TEST );
	setupCopyShader();
	gl_copy_vertices[0].vx1 = 0;
	gl_copy_vertices[0].vy1 = disp_height;
	gl_copy_vertices[1].vx1 = 0;
	gl_copy_vertices[1].vy1 = 0;
	gl_copy_vertices[2].vx1 = disp_width;
	gl_copy_vertices[2].vy1 = disp_height;
	gl_copy_vertices[3].vx1 = disp_width;
	gl_copy_vertices[3].vy1 = 0;
	glBufferData( GL_ARRAY_BUFFER, sizeof(gl_copy_vertices), &gl_copy_vertices, GL_DYNAMIC_DRAW );

	glUniform1i( copy_s_texColor_Location, 0 );
	glUniformMatrix4fv( copy_u_MVP_Location, 1, GL_FALSE, &gl_MVP_mat[0] );

	glDrawArrays( GL_TRIANGLE_STRIP, 0, 4 );

	disableCopyShader();
	glBindTexture( GL_TEXTURE_2D, 0 );
#else
	( void )srcTex;
	glDisable( GL_TEXTURE_2D );
	glRasterPos2f( -1, -1 );
	glCopyPixels( 0, 0, width, height, GL_COLOR );
#endif
}

static void simgraphgl_set_image_procs(bool is_global)
{
	if(  is_global  ) {
		g_simgraphgl.draw_normal = simgraphgl_draw_img_aux;
		g_simgraphgl.draw_color  = simgraphgl_draw_color_img;
		g_simgraphgl.draw_blend  = simgraphgl_draw_rezoomed_img_blend;
		g_simgraphgl.draw_alpha  = simgraphgl_draw_rezoomed_img_alpha;
		g_simgraphgl.current_tile_raster_width = gfx->get_tile_raster_width();
	}
	else {
		g_simgraphgl.draw_normal = simgraphgl_draw_base_img;
		g_simgraphgl.draw_color  = simgraphgl_draw_base_img;
		g_simgraphgl.draw_blend  = simgraphgl_draw_base_img_blend;
		g_simgraphgl.draw_alpha  = simgraphgl_draw_base_img_alpha;
		g_simgraphgl.current_tile_raster_width = gfx->get_base_tile_raster_width();
	}
}


void simgraphgl_set_light_color(int light_idx, rgb888_t day_colour, rgb888_t night_colour)
{
	display_day_lights[light_idx]   = day_colour;
	display_night_lights[light_idx] = night_colour;
}

void simgraphgl_DumpDebug() {
//	charatlas.dumpDebug();
//	rgbaatlas.dumpDebug();
}

/* context info
 *

 for all drawing functions, i want to know the context (relevant to drawing),
 so the context can be captured the drawing be deferred.
 we have to consider drawing order for pixels that are affected by multiple
 operations.

 so, in addition to the information to do the drawing operation,
 we also need to know where the drawing happens.

 when referencing textures, only reference to the GL texture is allowed,
 no referencing images or any of the other texture caches


 these generate textures

//this function initialises the index_tex of images, if needed. idempotent.
static GLuint getIndexImgTex(struct imd &image,
			     const PIXVAL *sp)

//this function initialises the base_tex of images, if needed. idempotent.
static GLuint getBaseImgTex(struct imd &image,
			     const PIXVAL *sp)

//this function creates new entries in the arrayInfo map and is idempotent when arrayInfo map is not cleared
static GLuint getArrayTex(const PIXVAL *arr, scr_coord_val w, scr_coord_val h)

//this function creates new entries in the charatlas and is idempotent when charatlas is not cleared
static GLuint getGlyphTex(uint32_t c, const font_t* fnt,
			 GLfloat &x1, GLfloat &y1,
			 GLfloat &x2, GLfloat &y2)

//creates/returns an entry in rgbmap_cache. idempotent, keys on code
static void updateRGBMap(GLuint &tex, PIXVAL *rgbmap, uint64_t code)






//changes base_tile_raster_width, tile_raster_width
scr_coord_val display_set_base_raster_width(scr_coord_val new_raster)

//using disp_width
sint16 display_get_width()

//changes disp_width
void display_set_actual_width(scr_coord_val w)

//using disp_height
sint16 display_get_height()

//changes disp_height
void display_set_height(scr_coord_val const h)

//using clips
clip_dimension display_get_clip_wh(CLIP_NUM_DEF0)

//changes clips
//using disp_width, disp_height
void display_set_clip_wh(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF, bool fit)

//changes clips
//using CLIP_NUM_PAR, disp_width, disp_height
void display_push_clip_wh(scr_coord_val x, scr_coord_val y, scr_coord_val w, scr_coord_val h  CLIP_NUM_DEF)

//changes clips
void display_swap_clip_wh(CLIP_NUM_DEF0)

//changes clips
void display_pop_clip_wh(CLIP_NUM_DEF0)

//changes clips
void add_poly_clip(int x0,int y0, int x1, int y1, int ribi  CLIP_NUM_DEF)

//changes clips
void clear_all_poly_clip(CLIP_NUM_DEF0)

//changes clips
void activate_ribi_clip(int ribi  CLIP_NUM_DEF)

//changes zoom_factor, tile_raster_width
//using base_tile_raster_width
void set_zoom_factor(int z)

//changes zoom_factor, tile_raster_width
//using base_tile_raster_width, zoom_factor
int zoom_factor_up()

//changes zoom_factor, tile_raster_width
//using base_tile_raster_width, zoom_factor
int zoom_factor_down()

//same context as updateRGBMap
//changing night_shift, rgbmap_day_night, specialcolormap_day_night, player_night
//using rgbmap_day_night_tex, player_offsets
void display_day_night_shift(int night)

//same context as updateRGBMap
//changes player_offsets, transparent_map_all_day, rgbmap_all_day, rgbmap_day_night, specialcolormap_day_night, player_night
//using night_shift, rgbmap_all_day_tex, rgbmap_day_night_tex, player_offsets
void display_set_player_color_scheme(const int player, const uint8 col1, const uint8 col2 )

//only images for context
void register_image(image_t *image_in)

//only images for context
//this one must flush the draw queue
void display_free_all_images_above( image_id above )

//only images for context
void display_get_image_offset(image_id image, scr_coord_val *xoff, scr_coord_val *yoff, scr_coord_val *xw, scr_coord_val *yw)

//only images for context
void display_get_base_image_offset(image_id image, scr_coord_val *xoff, scr_coord_val *yoff, scr_coord_val *xw, scr_coord_val *yw)

//this function draws
//same context as updateRGBMap, getIndexImgTex
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night, GL_STENCIL
//using rgbmap_all_day_tex, rgbmap_day_night_tex, CLIP_NUM_PAR, images, clips as clip rect, GL_STENCIL
void display_img_aligned( const image_id n, scr_rect area, int align, const int dirty)

//this function draws
//same context as updateRGBMap, getIndexImgTex
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night, GL_STENCIL
//using rgbmap_all_day_tex, rgbmap_day_night_tex, CLIP_NUM_PAR, images, clips as clip rect, GL_STENCIL
void display_img_aux(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr_raw, const int , const int   CLIP_NUM_DEF)

//this function draws
//same context as getIndexImgTex, updateRGBMap
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night, GL_STENCIL, clips
//using CLIP_NUM_DEFAULT, CLIP_NUM_PAR, clips for clip rect, rgbmap_current_tex, images, rgbmap_all_day_tex, rgbmap_day_night_tex, GL_STENCIL, disp_width, disp_height
void display_img_stretch( const stretch_map_t &imag, scr_rect area )

//this function draws
//same context as getIndexImgTex
//changes clips
//using CLIP_NUM_PAR, rgbmap_day_night_tex, images, clips, CLIPNUM_IGNORE, disp_width, disp_height
void display_img_stretch_blend( const stretch_map_t &imag, scr_rect area, FLAGGED_PIXVAL color )

//this function draws
//same context as getIndexImgTex, updateRGBMap
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night, GL_STENCIL
//using CLIP_NUM_PAR, clips for clip rect, rgbmap_current_tex, images, rgbmap_all_day_tex, rgbmap_day_night_tex, GL_STENCIL
void display_color_img(const image_id n, scr_coord_val xp, scr_coord_val yp, sint8 player_nr_raw, const int daynight, const int dirty  CLIP_NUM_DEF)

//this function draws
//same context as getIndexImgTex, updateRGBMap
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night, GL_STENCIL
//using CLIP_NUM_PAR, base_tile_raster_width, tile_raster_width, clips for clip rect, rgbmap_current_tex, images, rgbmap_all_day_tex, rgbmap_day_night_tex, GL_STENCIL
void display_base_img(const image_id n, scr_coord_val xp, scr_coord_val yp, const sint8 player_nr, const int daynight, const int dirty  CLIP_NUM_DEF)

//this function is pure.
PIXVAL display_blend_colors(PIXVAL background, PIXVAL foreground, int percent_blend)

//this function draws
//using clips
void display_blend_wh_rgb(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL colval, int percent_blend )

//this function draws
//same context as getIndexImgTex
//using CLIP_NUM_PAR, rgbmap_day_night_tex, images, clips
void display_rezoomed_img_blend(const image_id n, scr_coord_val xp, scr_coord_val yp, const signed char , const FLAGGED_PIXVAL color_index, const int , const int   CLIP_NUM_DEF)

//this function draws
//same context as getIndexImgTex, getBaseImgTex
//using CLIP_NUM_PAR, rgbmap_day_night_tex, images, clips
void display_rezoomed_img_alpha(const image_id n, const unsigned alpha_n, const unsigned alpha_flags, scr_coord_val xp, scr_coord_val yp, const signed char , const FLAGGED_PIXVAL color_index, const int , const int  CLIP_NUM_DEF)

//this function draws
//same context as getIndexImgTex, updateRGBMap
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night
//using CLIP_NUM_PAR, base_tile_raster_width, tile_raster_width, clips for clip rect, rgbmap_current_tex, rgbmap_all_day_tex, rgbmap_day_night_tex, images
void display_base_img_blend(const image_id n, scr_coord_val xp, scr_coord_val yp, const signed char player_nr, const FLAGGED_PIXVAL color_index, const int daynight, const int dirty  CLIP_NUM_DEF)

//this function draws
//same context as getIndexImgTex, getBaseImgTex, updateRGBMap
//changes player_day, player_night, rgbmap_all_day, rgbmap_current, rgbmap_current_tex, rgbmap_day_night
//using CLIP_NUM_PAR, base_tile_raster_width, tile_raster_width, clips for clip rect, rgbmap_current_tex, rgbmap_all_day_tex, rgbmap_day_night_tex, images
void display_base_img_alpha(const image_id n, const image_id alpha_n, const unsigned alpha_flags, scr_coord_val xp, scr_coord_val yp, const signed char player_nr, const FLAGGED_PIXVAL color_index, const int daynight, const int dirty  CLIP_NUM_DEF)

//this function draws; draw on entire viewport, but is predictable
//using disp_height, disp_width
void display_scroll_band(scr_coord_val start_y, scr_coord_val x_offset, scr_coord_val h)

//this function draws
//using disp_width, disp_height
void display_fillbox_wh_rgb(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty)

//this function draws
//using clips for clip rect
void display_fillbox_wh_clip_rgb(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, PIXVAL color, bool dirty  CLIP_NUM_DEF)

//this function draws
//using disp_width, disp_height
void display_vline_wh_rgb(const scr_coord_val xp, scr_coord_val yp, scr_coord_val h, const PIXVAL color, bool dirty)

//this function draws
//using clips for cliprect
void display_vline_wh_clip_rgb(const scr_coord_val xp, scr_coord_val yp, scr_coord_val h, const PIXVAL color, bool dirty  CLIP_NUM_DEF)

//this function draws
//same context as getArrayTex
//using clips
void display_array_wh(scr_coord_val xp, scr_coord_val yp, scr_coord_val w, scr_coord_val h, const PIXVAL *arr)

//this clears charatlas
//changes default_font, default_font_ascent, default_font_linespace
bool display_load_font(const char *fname, bool reload)

//no context
size_t get_next_char(const char* text, size_t pos)

//no context
sint32 get_prev_char(const char* text, sint32 pos)

//using default_font
scr_coord_val display_get_char_width(utf32 c)

//using default_font
scr_coord_val display_get_char_max_width(const char* text, size_t len)

//using default_font
utf32 get_next_char_with_metrics(const char* &text, unsigned char &byte_length, unsigned char &pixel_width)

//using default_font
bool has_character( utf16 char_code )

//using default_font
size_t display_fit_proportional( const char *text, scr_coord_val max_width, scr_coord_val ellipsis_width )

//using default_font
utf32 get_prev_char_with_metrics(const char* &text, const char *const text_start, unsigned char &byte_length, unsigned char &pixel_width)

//using default_font
int display_calc_proportional_string_len_width(const char *text, size_t len)

//using default_font
void display_calc_proportional_multiline_string_len_width(int &xw, int &yh, const char *text, size_t len)

//this function draws
//same context as getGlyphTex
//using clips, disp_width, disp_height, default_font
int display_text_proportional_len_clip_rgb(scr_coord_val x, scr_coord_val y, const char* txt, control_alignment_t flags, const PIXVAL color, bool , sint32 len  CLIP_NUM_DEF)

//this function draws
//same context as getGlyphTex
//using CLIP_NUM_DEFAULT, default_font, clips, disp_width, disp_height
scr_coord_val display_proportional_ellipsis_rgb( scr_rect r, const char *text, int align, const PIXVAL color, const bool dirty, bool shadowed, PIXVAL shadow_color)

//this function draws
//using disp_width, disp_height
void display_ddd_box_rgb(scr_coord_val x1, scr_coord_val y1, scr_coord_val w, scr_coord_val h, PIXVAL tl_color, PIXVAL rd_color, bool dirty)

//this function draws
//same context as getGlyphTex
//using CLIP_NUM_DEFAULT, clips, disp_width, disp_height, default_font
void display_outline_proportional_rgb(scr_coord_val xpos, scr_coord_val ypos, PIXVAL text_color, PIXVAL shadow_color, const char *text, int dirty, sint32 len)

//this function draws
//same context as getGlyphTex
//using CLIP_NUM_DEFAULT, clips, disp_width, disp_height, default_font
void display_shadow_proportional_rgb(scr_coord_val xpos, scr_coord_val ypos, PIXVAL text_color, PIXVAL shadow_color, const char *text, int dirty, sint32 len)

//this function draws
//using clips for clip rect
void display_ddd_box_clip_rgb(scr_coord_val x1, scr_coord_val y1, scr_coord_val w, scr_coord_val h, PIXVAL tl_color, PIXVAL rd_color)

//this function draws
//same context as getGlyphTex
//using clips, disp_width, disp_height, default_font
void display_ddd_proportional_clip(scr_coord_val xpos, scr_coord_val ypos, scr_coord_val width, scr_coord_val hgt, FLAGGED_PIXVAL ddd_color, FLAGGED_PIXVAL text_color, const char *text, int dirty  CLIP_NUM_DEF)

//this function draws
//same context as getGlyphTex
//using clips, disp_width, disp_height, default_font
int display_multiline_text_rgb(scr_coord_val x, scr_coord_val y, const char *buf, PIXVAL color)

//this function draws
//using clips for clip rect
void display_direct_line_rgb(const scr_coord_val x, const scr_coord_val y, const scr_coord_val xx, const scr_coord_val yy, const PIXVAL colval)

//this function draws
//using clips for clip rect
void display_direct_line_dotted_rgb(const scr_coord_val x, const scr_coord_val y, const scr_coord_val xx, const scr_coord_val yy, const scr_coord_val draw, const scr_coord_val dontDraw, const PIXVAL colval)

//this function draws
//using clips for clip rect
void display_circle_rgb( scr_coord_val x0, scr_coord_val  y0, int radius, const PIXVAL colval )

//this function draws
//using clips for clip rect
void display_filled_circle_rgb( scr_coord_val x0, scr_coord_val  y0, int radius, const PIXVAL colval )

//this function draws
//using clips for clip rect
void draw_bezier_rgb(scr_coord_val Ax, scr_coord_val Ay, scr_coord_val Bx, scr_coord_val By, scr_coord_val ADx, scr_coord_val ADy, scr_coord_val BDx, scr_coord_val BDy, const PIXVAL colore, scr_coord_val draw, scr_coord_val dontDraw)

//this function draws
//using disp_width, disp_height
void display_right_triangle_rgb(scr_coord_val x, scr_coord_val y, scr_coord_val height, const PIXVAL colval, const bool dirty)

*/
